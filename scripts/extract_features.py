"""Turn every image into one feature vector per frozen backbone.

Input: --data-dir is the raw data root, --samples is samples.csv from prepare_splits.py.
Output: features/<backbone>.npy (rows follow samples.csv), samples.csv, run.json.
Under torchrun each process embeds a strided shard; the main process merges the shards.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from skinshift.cli import base_parser, load_config, seed_everything, start_run, write_run_info
from skinshift.features.backbones import BACKBONES, FeatureExtractor, preprocess
from skinshift.runtime import process_group, resolve_runtime


class ImageFiles(Dataset):
    def __init__(self, paths: list[Path], transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def embed(name: str, paths: list[Path], device: torch.device, config: dict) -> np.ndarray:
    spec = BACKBONES[name]
    model = FeatureExtractor(spec).to(device)
    loader = DataLoader(
        ImageFiles(paths, preprocess(spec)),
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
    )
    chunks = []
    for step, images in enumerate(loader):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            chunks.append(model(images.to(device)).float().cpu().numpy())
        if step % 50 == 0:
            print(f"{name}: {step * config['batch_size']}/{len(paths)}", flush=True)
    return np.concatenate(chunks) if chunks else np.zeros((0, 0), dtype=np.float32)


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument(
        "--reuse-shards",
        type=Path,
        help="Earlier, interrupted extract_features run whose finished shards are reused.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    runtime = resolve_runtime(args.device)
    seed_everything(config["seed"])
    if runtime.device.type == "cpu":
        torch.set_num_threads(config["cpu_threads"])

    samples = pd.read_csv(args.samples)
    backbones = config["backbones"]
    if args.smoke:
        samples = samples.groupby("dataset").head(config["smoke_rows"] // 2).reset_index(drop=True)
        backbones = config["smoke_backbones"]

    with process_group(runtime):
        rank = dist.get_rank() if runtime.distributed else 0
        output_dir = args.output_dir
        if runtime.is_main:
            start_run(output_dir)
            (output_dir / "features").mkdir()
            (output_dir / "shards").mkdir()
        if runtime.distributed:
            dist.barrier(device_ids=[runtime.local_rank])

        rows = np.arange(len(samples))[rank :: runtime.world_size]
        paths = [args.data_dir / samples["image_path"].iloc[row] for row in rows]
        reused = []
        for name in backbones:
            shard = f"{name}-{rank}.npy"
            old = args.reuse_shards / "shards" / shard if args.reuse_shards else None
            if old is not None and old.is_file() and len(np.load(old, mmap_mode="r")) == len(rows):
                shutil.copy(old, output_dir / "shards" / shard)
                reused.append(name)
                print(f"{name}: reused {old}", flush=True)
                continue
            features = embed(name, paths, runtime.device, config)
            np.save(output_dir / "shards" / shard, features)
        if runtime.distributed:
            dist.barrier(device_ids=[runtime.local_rank])

        if runtime.is_main:
            for name in backbones:
                merged = None
                for shard_rank in range(runtime.world_size):
                    shard = np.load(output_dir / "shards" / f"{name}-{shard_rank}.npy")
                    if merged is None:
                        merged = np.zeros((len(samples), shard.shape[1]), dtype=np.float32)
                    merged[shard_rank :: runtime.world_size] = shard
                np.save(output_dir / "features" / f"{name}.npy", merged)
                print(f"{name}: {merged.shape}")
            shutil.rmtree(output_dir / "shards")
            samples.to_csv(output_dir / "samples.csv", index=False)
            config = {**config, "reused_backbones": reused}
            write_run_info(output_dir, args, config, runtime, [args.samples])


if __name__ == "__main__":
    main()
