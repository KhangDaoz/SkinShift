"""Experiment E2: does clinical metadata help, and more so on blurry images?

--data-dir is an extract_features.py run; --e1-run is the train_domain_shift.py run whose
main backbone is used. Three inputs (image, clinical, image+clinical) are compared in two
settings: domain shift (train on HAM10000 with the shared fields) and in-domain (train on
PAD-UFES-20 with the shared fields plus the PAD-UFES-20 symptoms). The PAD-UFES-20 test set
is split into sharp and blurry images at a sharpness threshold taken from PAD-UFES-20 train.
Output: metrics.json, selection/*.csv, predictions/*.npy.
"""

import json
from pathlib import Path

import numpy as np

from skinshift.cli import base_parser, load_config, seed_everything, start_run, write_run_info
from skinshift.data.labels import CLASSES
from skinshift.experiment import (
    save_json,
    select_and_fit,
    selection_summary,
    smoke_subset,
    split_indices,
    test_report,
    with_smoke,
)
from skinshift.features.tabular import CLINICAL_SETS, design_matrix, load_features, load_samples
from skinshift.models.selection import model_proba
from skinshift.runtime import resolve_runtime


def main() -> None:
    parser = base_parser(__doc__, selects_models=True)
    parser.add_argument("--e1-run", type=Path, required=True)
    args = parser.parse_args()
    raw_config = load_config(args.config)
    config = with_smoke(raw_config, args.smoke)
    runtime = resolve_runtime(args.device)
    if args.device == "cuda":
        config["tabpfn"] = {**config["tabpfn"], "device": "cuda"}
    seed_everything(config["seed"])
    output_dir = start_run(args.output_dir)
    (output_dir / "selection").mkdir()
    (output_dir / "predictions").mkdir()

    backbone = config["backbone"]
    if backbone == "main":
        backbone = json.loads((args.e1_run / "metrics.json").read_text())["main_backbone"]
    samples = load_samples(args.data_dir)
    rows = np.arange(len(samples))
    if args.smoke:
        rows = smoke_subset(samples, config["rows_per_class_split"], config["seed"])
    samples = samples.iloc[rows].reset_index(drop=True)
    image = load_features(args.data_dir, backbone)[rows]
    y = samples["y"].to_numpy()
    groups = samples["group_id"].to_numpy()
    parts = split_indices(samples)
    sharpness = samples["sharpness"].to_numpy()
    threshold = float(np.quantile(sharpness[parts["pad_train"]], config["sharpness_quantile"]))
    scored = np.concatenate([parts["ham_val"], parts["pad_calib"]])
    if args.evaluate_test:
        scored = np.concatenate([scored, parts["pad_test"]])

    metrics: dict = {"backbone": backbone, "sharpness_threshold": threshold, "settings": {}}
    for setting, spec in config["settings"].items():
        all_fields = CLINICAL_SETS[spec["clinical"]]
        predictions = {}
        entry: dict = {"clinical_fields": list(all_fields), "inputs": {}}
        for name in config["inputs"]:
            use_image = name != "clinical"
            fields = all_fields if name != "image" else ()
            x = design_matrix(samples, image if use_image else None, fields)
            pca_dims = config["pca_dims"] if use_image else [None]
            table, model = select_and_fit(
                x, y, groups, parts, spec["domain"], fields, config, pca_dims
            )
            table.to_csv(output_dir / "selection" / f"{setting}__{name}.csv", index=False)
            best = table.iloc[0]
            entry["inputs"][name] = selection_summary(table)
            print(f"{setting} / {name}: {best['key']} BA={best['balanced_accuracy']:.4f}")
            probs = np.full((len(samples), len(CLASSES)), np.nan)
            probs[scored] = model_proba(model, x.iloc[scored])
            np.save(output_dir / "predictions" / f"{setting}__{name.replace('+', '_')}.npy", probs)
            predictions[name] = probs

        if args.evaluate_test:
            test = parts["pad_test"]
            pairs = [("image+clinical", "image"), ("image+clinical", "clinical")]
            subsets = {
                "all": test,
                "sharp": test[sharpness[test] >= threshold],
                "blurry": test[sharpness[test] < threshold],
            }
            entry["pad_test"] = {
                subset: test_report(
                    y[idx],
                    groups[idx],
                    {name: p[idx].argmax(1) for name, p in predictions.items()},
                    pairs,
                    config["bootstrap"],
                    config["seed"],
                )
                for subset, idx in subsets.items()
                if len(idx)
            }
            entry["pad_test_class_counts"] = {
                subset: np.bincount(y[idx], minlength=len(CLASSES)).tolist()
                for subset, idx in subsets.items()
            }
        metrics["settings"][setting] = entry

    save_json(output_dir / "metrics.json", metrics)
    write_run_info(
        output_dir,
        args,
        raw_config,
        runtime,
        [args.data_dir / "samples.csv", args.e1_run / "metrics.json"],
    )


if __name__ == "__main__":
    main()
