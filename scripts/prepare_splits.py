"""S0: split both datasets by group (ADR 0001) and measure image sharpness (ADR 0006)."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from skinshift.data import ham10000, pad_ufes20
from skinshift.data.sharpness import laplacian_variance, sharpness_groups, thresholds
from skinshift.data.splits import assign_folds, check_groups_disjoint, split_by_folds
from skinshift.runtime import base_parser, finish_run, start_run, write_json

READERS = {"ham10000": ham10000, "pad_ufes20": pad_ufes20}


def subsample_groups(frame: pd.DataFrame, n_groups: int, seed: int) -> pd.DataFrame:
    groups = frame["group"].drop_duplicates().sample(frac=1.0, random_state=seed)
    return frame[frame["group"].isin(set(groups.iloc[:n_groups]))].reset_index(drop=True)


def main() -> None:
    args = base_parser(__doc__).parse_args()
    metadata_files = [
        args.data_dir / "HAM10000" / "HAM10000_metadata.csv",
        args.data_dir / "PAD-UFES-20" / "metadata.csv",
    ]
    run = start_run(args, input_files=metadata_files)
    cfg, log = run.config, run.log
    out = run.output_dir / "splits"
    out.mkdir()
    summary = {}
    frames = {}
    for domain, reader in READERS.items():
        frame = reader.load(args.data_dir)
        if cfg["max_groups"]:
            frame = subsample_groups(frame, cfg["max_groups"][domain], run.seed)
        labels, groups = frame["label"].to_numpy(), frame["group"].to_numpy()
        frame["split"] = split_by_folds(labels, groups, cfg["parts"][domain], run.seed)
        check_groups_disjoint(frame)
        frame["cv_fold"] = -1
        train = frame["split"].eq("train").to_numpy()
        frame.loc[train, "cv_fold"] = assign_folds(
            labels[train], groups[train], cfg["cv_folds"], run.seed
        )
        log.info("Measuring sharpness of %d %s images", len(frame), domain)
        frame["sharpness"] = Parallel(n_jobs=cfg["n_jobs"])(
            delayed(laplacian_variance)(p, cfg["sharpness_width"]) for p in frame["path"]
        )
        frames[domain] = frame

    pad = frames["pad_ufes20"]
    cuts = thresholds(pad.loc[pad["split"].eq("train"), "sharpness"].to_numpy())
    for frame in frames.values():
        group, tertile = sharpness_groups(frame["sharpness"].to_numpy(), cuts)
        is_pad = frame["domain"].eq("pad_ufes20").to_numpy()
        frame["sharpness_group"] = np.where(is_pad, group, "")
        frame["sharpness_tertile"] = np.where(is_pad, tertile, "")
    write_json(out / "sharpness_thresholds.json", {"fitted_on": "pad_ufes20/train", **cuts})

    for domain, frame in frames.items():
        frame.to_csv(out / f"{domain}.csv", index=False)
        counts = pd.crosstab(frame["label_name"], frame["split"])
        summary[domain] = {
            "images": len(frame),
            "groups": int(frame["group"].nunique()),
            "groups_in_several_parts": 0,
            "images_per_split": frame["split"].value_counts().to_dict(),
            "groups_per_split": frame.groupby("split")["group"].nunique().to_dict(),
            "images_per_class_split": counts.to_dict(),
        }
        log.info("%s\n%s", domain, counts)
    pad = frames["pad_ufes20"]
    summary["pad_ufes20"]["sharpness_groups_by_split"] = pd.crosstab(
        pad["sharpness_group"], pad["split"]
    ).to_dict()
    write_json(run.output_dir / "metrics.json", summary)
    finish_run(run)


if __name__ == "__main__":
    main()
