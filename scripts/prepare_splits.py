"""Merge labels, clean clinical fields, measure sharpness and split both datasets (K0)."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from skinshift.data import ham10000, pad_ufes20
from skinshift.data.common import find_file
from skinshift.data.sharpness import laplacian_variance
from skinshift.data.splits import assign_splits, group_folds
from skinshift.runtime import base_parser, load_config, start_run, write_json


def smoke_subset(frame: pd.DataFrame, max_per_class: int, seed: int) -> pd.DataFrame:
    """Keep whole groups until each class has about max_per_class images."""
    rng = np.random.default_rng(seed)
    keep = []
    for _, rows in frame.groupby("label"):
        groups = np.array(sorted(rows["group"].unique()), dtype=object)
        rng.shuffle(groups)
        count = 0
        for g in groups:
            if count >= max_per_class:
                break
            keep.append(g)
            count += int((rows["group"] == g).sum())
    return frame[frame["group"].isin(keep)].reset_index(drop=True)


def main() -> None:
    args = base_parser(__doc__).parse_args()
    config = load_config(args.config, args.smoke)
    inputs = [
        find_file(args.data_dir, "HAM10000_metadata.csv"),
        find_file(args.data_dir, "metadata.csv", must_contain="patient_id"),
    ]
    log = start_run(args, config, inputs=inputs)
    seed = int(config["seed"])
    summary = {}
    for name, module in (("ham10000", ham10000), ("pad_ufes20", pad_ufes20)):
        frame = module.load(args.data_dir)
        if "max_per_class" in config:
            frame = smoke_subset(frame, int(config["max_per_class"]), seed)
        frame.insert(0, "domain", name)
        frame["split"] = assign_splits(frame, config["parts"][name], seed, int(config["n_folds"]))
        frame["cv_fold"] = -1
        if name == "pad_ufes20":
            train = frame["split"] == "train"
            folds = group_folds(frame[train], int(config["pad_cv_folds"]), seed)
            frame.loc[train, "cv_fold"] = folds
        measure = partial(laplacian_variance, width=int(config["sharpness_width"]))
        paths = [args.data_dir / p for p in frame["path"]]
        with ProcessPoolExecutor(int(config["workers"])) as pool:
            frame["sharpness"] = list(pool.map(measure, paths, chunksize=32))
        out = args.output_dir / "splits"
        out.mkdir(exist_ok=True)
        frame.to_csv(out / f"{name}.csv", index=False)
        counts = frame.groupby(["split", "label"]).size().unstack(fill_value=0)
        groups = frame.groupby("split")["group"].nunique()
        overlap = frame.groupby("group")["split"].nunique().max()
        if overlap != 1:
            raise RuntimeError(f"{name}: a group is spread over {overlap} splits.")
        log.info("%s: %d images\n%s", name, len(frame), counts)
        summary[name] = {
            "images": len(frame),
            "groups": groups.to_dict(),
            "counts": counts.to_dict(orient="index"),
        }
    # ADR 0006: thresholds come from PAD-UFES-20 train only and apply to every row.
    out = args.output_dir / "splits"
    frames = {d: pd.read_csv(out / f"{d}.csv", dtype={"group": str}) for d in summary}
    pad_train = frames["pad_ufes20"].query("split == 'train'")["sharpness"]
    median = float(pad_train.median())
    tertiles = [float(q) for q in pad_train.quantile([1 / 3, 2 / 3])]
    for domain, frame in frames.items():
        frame["sharpness_group"] = np.where(frame["sharpness"] >= median, "sharp", "blurry")
        frame["sharpness_tertile"] = np.digitize(frame["sharpness"], tertiles)
        frame.to_csv(out / f"{domain}.csv", index=False)
    thresholds = {"median": median, "tertiles": tertiles, "fitted_on": "pad_ufes20 train"}
    write_json(out / "sharpness_thresholds.json", thresholds)
    summary["sharpness"] = thresholds
    write_json(args.output_dir / "metrics.json", summary)
    log.info("Done")


if __name__ == "__main__":
    main()
