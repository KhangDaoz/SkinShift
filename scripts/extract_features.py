"""Extract frozen PyTorch backbone features for every image of both domains (G1)."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from skinshift.data.common import sample_ids
from skinshift.data.loading import load_splits, split_files
from skinshift.features.backbones import BACKBONES, ImageSet, load_backbone
from skinshift.runtime import (
    barrier,
    base_parser,
    load_config,
    process_group,
    resolve_runtime,
    start_run,
)


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--backbones", nargs="*", help="Override the config list.")
    parser.add_argument("--weights-dir", type=Path, help="Copies of gated Hugging Face repos.")
    args = parser.parse_args()
    config = load_config(args.config, args.smoke)
    names = args.backbones or config["backbones"]
    unknown = sorted(set(names) - set(BACKBONES))
    if unknown:
        raise ValueError(f"Unknown PyTorch backbones {unknown}.")
    runtime = resolve_runtime(args.device)
    with process_group(runtime):
        log = start_run(args, config, runtime, inputs=split_files(args.inputs))
        frame = pd.concat(load_splits(args.inputs).values(), ignore_index=True)
        ids = np.array(sample_ids(frame))
        paths = [args.data_dir / p for p in frame["path"]]
        mine = np.arange(len(frame))[runtime.rank :: runtime.world_size]
        specs = [BACKBONES[n] for n in names]
        models = {s.name: load_backbone(s, args.weights_dir).to(runtime.device) for s in specs}
        loader = torch.utils.data.DataLoader(
            ImageSet([paths[i] for i in mine], specs),
            batch_size=int(config["batch_size"]),
            num_workers=int(config["workers"]),
            pin_memory=runtime.device.type == "cuda",
        )
        chunks: dict[str, list[np.ndarray]] = {n: [] for n in names}
        with torch.inference_mode(), torch.autocast(runtime.device.type, enabled=runtime.fp16):
            for step, batch in enumerate(loader):
                for name, model in models.items():
                    pixels = batch[name].to(runtime.device, non_blocking=True)
                    chunks[name].append(model(pixels).float().cpu().numpy())
                if step % 20 == 0:
                    log.info("batch %d/%d", step, len(loader))
        parts = args.output_dir / "_parts"
        if runtime.is_main:
            parts.mkdir(exist_ok=True)
        barrier(runtime)
        for name in names:
            feats = np.concatenate(chunks[name]).astype(np.float32)
            np.savez(parts / f"{name}-{runtime.rank}.npz", index=mine, X=feats)
        barrier(runtime)
        if runtime.is_main:
            out = args.output_dir / "features"
            out.mkdir(exist_ok=True)
            for name in names:
                X = np.zeros((len(frame), BACKBONES[name].dim), dtype=np.float32)
                for rank in range(runtime.world_size):
                    part = np.load(parts / f"{name}-{rank}.npz")
                    X[part["index"]] = part["X"]
                    (parts / f"{name}-{rank}.npz").unlink()
                if not np.isfinite(X).all():
                    raise RuntimeError(f"{name}: non-finite features.")
                np.savez(out / f"{name}.npz", ids=ids, X=X)
                log.info("%s: %s", name, X.shape)
            parts.rmdir()
            log.info("Done")


if __name__ == "__main__":
    main()
