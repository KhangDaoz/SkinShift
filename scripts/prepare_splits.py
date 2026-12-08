"""Merge labels, clean clinical fields, score sharpness and split both datasets by group.

Output: samples.csv, one row per image with its split, and run.json.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pandas as pd

from skinshift.cli import base_parser, load_config, seed_everything, start_run, write_run_info
from skinshift.data.ham10000 import load_ham10000
from skinshift.data.pad_ufes_20 import load_pad_ufes_20
from skinshift.data.quality import sharpness
from skinshift.data.splits import group_split
from skinshift.runtime import resolve_runtime


def split_dataset(frame: pd.DataFrame, spec: dict, seed: int) -> pd.DataFrame:
    frame = frame.copy()
    frame["split"] = group_split(
        frame["label"], frame["group_id"], spec["parts"], spec["fractions"], seed
    )
    return frame


def main() -> None:
    args = base_parser(__doc__).parse_args()
    config = load_config(args.config)
    runtime = resolve_runtime("cpu")  # No PyTorch work here; --device is accepted and ignored.
    seed_everything(config["seed"])
    output_dir = start_run(args.output_dir)

    ham = load_ham10000(args.data_dir / "HAM10000")
    pad = load_pad_ufes_20(args.data_dir / "PAD-UFES-20")
    if args.smoke:
        rows = config["smoke_rows_per_dataset"]
        ham = ham.sample(rows, random_state=config["seed"])
        pad = pad.sample(rows, random_state=config["seed"])
    ham = split_dataset(ham, config["ham10000"], config["seed"])
    pad = split_dataset(pad, config["pad_ufes_20"], config["seed"])
    samples = pd.concat([ham, pad], ignore_index=True)

    score = partial(sharpness, size=config["sharpness_width"])
    paths = [args.data_dir / path for path in samples["image_path"]]
    with ProcessPoolExecutor(config["workers"]) as pool:
        samples["sharpness"] = list(pool.map(score, paths, chunksize=32))

    samples.to_csv(output_dir / "samples.csv", index=False)
    summary = samples.groupby(["dataset", "split", "label"]).size().unstack(fill_value=0)
    print(summary.to_string())
    write_run_info(
        output_dir,
        args,
        config,
        runtime,
        [
            args.data_dir / "HAM10000" / "HAM10000_metadata.csv",
            args.data_dir / "PAD-UFES-20" / "metadata.csv",
        ],
    )
    print(f"Wrote {len(samples)} rows to {output_dir / 'samples.csv'}")


if __name__ == "__main__":
    main()
