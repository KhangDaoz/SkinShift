import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "valid", "test")


def read_split(path, max_bytes, limit):
    features, labels = [], []
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"Comment", "Toxicity"}.issubset(rows.fieldnames or []):
            raise ValueError(f"Expected Comment and Toxicity columns in {path}")
        for row in rows:
            comment = unicodedata.normalize("NFC", row["Comment"] or "")
            tokens = [byte + 1 for byte in comment.encode("utf-8")[:max_bytes]]
            features.append(tokens + [0] * (max_bytes - len(tokens)))
            label = int(row["Toxicity"])
            if label not in (0, 1):
                raise ValueError(f"Expected a binary Toxicity label in {path}")
            labels.append(label)
            if len(labels) == limit:
                break
    if not labels:
        raise ValueError(f"Empty split: {path}")
    return TensorDataset(torch.tensor(features), torch.tensor(labels))


class ByteCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(257, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 32, kernel_size=5, padding=2)
        self.classifier = nn.Linear(32, 2)

    def forward(self, tokens):
        embedded = self.embedding(tokens).transpose(1, 2)
        features = self.conv(embedded).relu().masked_fill(tokens[:, None, :] == 0, 0)
        return self.classifier(features.amax(dim=-1))


@torch.inference_mode()
def evaluate(model, dataset, batch_size, device):
    model.eval()
    confusion = torch.zeros(2, 2, dtype=torch.long, device=device)
    for tokens, targets in DataLoader(dataset, batch_size=batch_size):
        targets = targets.to(device)
        predictions = model(tokens.to(device)).argmax(dim=1)
        confusion += torch.bincount(2 * targets + predictions, minlength=4).reshape(2, 2)

    confusion = confusion.cpu()
    true_positives = confusion.diag()
    precision = true_positives / confusion.sum(dim=0).clamp_min(1)
    recall = true_positives / confusion.sum(dim=1).clamp_min(1)
    f1 = 2 * true_positives / (confusion.sum(dim=0) + confusion.sum(dim=1)).clamp_min(1)
    return {
        "macro_f1": f1.mean().item(),
        "toxic_f1": f1[1].item(),
        "toxic_precision": precision[1].item(),
        "toxic_recall": recall[1].item(),
        "confusion_matrix": confusion.tolist(),
    }


def train(args, config, device, distributed, is_main):
    torch.manual_seed(config["seed"])
    split_names = SPLITS if args.evaluate_test else SPLITS[:2]
    paths = {name: args.data_dir / f"ViCTSD_{name}.csv" for name in split_names}
    limit = 128 if args.smoke else None
    datasets = {name: read_split(path, config["max_bytes"], limit) for name, path in paths.items()}
    if is_main:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
        )
        metadata = {
            "git_commit": head.stdout.strip() or None,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "world_size": dist.get_world_size() if distributed else 1,
            "fp16": device.type == "cuda",
            "config": config,
            "smoke": args.smoke,
            "data_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
            "examples": {name: len(dataset) for name, dataset in datasets.items()},
        }
        (args.output_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")

    train_data = datasets["train"]
    sampler = DistributedSampler(train_data, seed=config["seed"]) if distributed else None
    batches = DataLoader(train_data, batch_size=config["batch_size"], shuffle=sampler is None, sampler=sampler)
    model = ByteCNN().to(device)
    training_model = DistributedDataParallel(model, device_ids=[device.index]) if distributed else model
    optimizer = torch.optim.AdamW(training_model.parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    # Give each class equal total weight in the training split.
    counts = torch.bincount(train_data.tensors[1], minlength=2)
    weights = (counts.sum() / (2 * counts.clamp_min(1))).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best_f1 = -1.0
    history = []
    checkpoint = args.output_dir / "best.pt"

    for epoch in range(config["epochs"]):
        if sampler is not None:
            sampler.set_epoch(epoch)
        training_model.train()
        for tokens, targets in batches:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_fn(training_model(tokens.to(device)), targets.to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        if is_main:
            metrics = evaluate(model, datasets["valid"], config["batch_size"], device)
            history.append({"epoch": epoch + 1, "validation": metrics})
            print(json.dumps(history[-1]), flush=True)
            if metrics["macro_f1"] > best_f1:
                best_f1 = metrics["macro_f1"]
                torch.save(model.state_dict(), checkpoint)
            (args.output_dir / "metrics.json").write_text(json.dumps({"history": history}, indent=2) + "\n")

    if is_main and args.evaluate_test:
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        test = evaluate(model, datasets["test"], config["batch_size"], device)
        print(json.dumps({"test": test}), flush=True)
        (args.output_dir / "metrics.json").write_text(json.dumps({"history": history, "test": test}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Train the ViCTSD byte CNN baseline.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/victsd.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Train one epoch with 128 rows per split.")
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate the best checkpoint on test.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.smoke:
        config["epochs"] = 1

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed and args.device != "cuda":
        parser.error("Use --device cuda to run with multiple processes.")
    if args.device == "cuda" and torch.cuda.device_count() < world_size:
        parser.error(f"CUDA run needs {world_size} visible GPU(s); found {torch.cuda.device_count()}.")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}" if args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group("nccl")

    try:
        is_main = not distributed or dist.get_rank() == 0
        train(args, config, device, distributed, is_main)
        if distributed:
            dist.barrier(device_ids=[local_rank])
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
