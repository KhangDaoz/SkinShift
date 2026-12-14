"""S1: extract frozen image features for every image in the split files, once per backbone."""

import os
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from skinshift.data.loading import load_splits, split_files
from skinshift.features.backbones import BACKBONES, load_backbone
from skinshift.runtime import base_parser, finish_run, start_run, write_json

os.environ.setdefault("HF_HUB_OFFLINE", "1")


class Images(Dataset):
    def __init__(self, paths: list[str], transform) -> None:
        self.paths, self.transform = paths, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.paths[i]) as image:
            return self.transform(image.convert("RGB"))


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--backbones", nargs="*", default=None)
    args = parser.parse_args()
    run = start_run(args)
    cfg, log, device = run.config, run.log, run.runtime.device
    frame = load_splits(args.inputs)
    split_files(args.inputs)  # fail early if a split file is missing
    out = run.output_dir / "features"
    out.mkdir()
    timing = {}
    for name in args.backbones or cfg["backbones"]:
        start = time.time()
        model, transform = load_backbone(name)
        model.to(device)
        loader = DataLoader(
            Images(frame["path"].tolist(), transform),
            batch_size=cfg["batch_size"],
            num_workers=cfg["num_workers"],
            pin_memory=device.type == "cuda",
        )
        chunks = []
        with torch.inference_mode(), torch.autocast(device.type, enabled=run.runtime.fp16):
            for batch in loader:
                chunks.append(model(batch.to(device, non_blocking=True)).float().cpu().numpy())
        features = np.concatenate(chunks).astype(np.float32)
        if features.shape[1] != BACKBONES[name].dim or not np.isfinite(features).all():
            raise ValueError(f"{name}: bad features, shape {features.shape}")
        np.savez(out / f"{name}.npz", ids=frame["id"].to_numpy(dtype=str), X=features)
        timing[name] = {"seconds": time.time() - start, "shape": list(features.shape)}
        log.info("%s: %s in %.0f s", name, features.shape, timing[name]["seconds"])
        del model
        torch.cuda.empty_cache()
    write_json(run.output_dir / "metrics.json", timing)
    finish_run(run)


if __name__ == "__main__":
    main()
