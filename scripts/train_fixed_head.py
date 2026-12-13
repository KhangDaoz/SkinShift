"""Fixed-classifier controls for H2 and H3: every backbone and input uses the same classifier.

--data-dir is an extract_features.py run; --e1-run is the train_domain_shift.py run that
names the main backbone. One classifier family replaces the full grid: logistic regression
in configs/train_fixed_head.json, TabPFN v2.5 in configs/train_fixed_head_tabpfn.json, which
needs a GPU for the full run. Its hyperparameters and PCA size are still chosen as in the main
pipeline, on HAM10000 validation for source models and by group cross-validation on
PAD-UFES-20 train for target models, so only the classifier switch is removed.
With --evaluate-test, on the PAD-UFES-20 test set:
  * h3: drop = BA(target) - BA(source) per backbone and paired differences of drops;
  * e2: image against image+clinical in both E2 settings, overall and by sharpness, with
    the interaction (gain on blurry minus gain on sharp images).
Output: metrics.json, selection/*.csv.
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from skinshift.cli import base_parser, load_config, seed_everything, start_run, write_run_info
from skinshift.evaluation.metrics import bootstrap, classification_metrics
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


def fit_and_predict(x, y, groups, parts, domain, fields, config, pca_dims, path):
    table, model = select_and_fit(x, y, groups, parts, domain, fields, config, pca_dims)
    table.to_csv(path, index=False)
    print(f"   {path.stem}: {table.iloc[0]['key']} BA={table.iloc[0]['balanced_accuracy']:.4f}")
    return selection_summary(table), model


def main() -> None:
    parser = base_parser(__doc__, selects_models=True)
    parser.add_argument("--e1-run", type=Path, required=True)
    args = parser.parse_args()
    raw_config = load_config(args.config)
    config = with_smoke(raw_config, args.smoke)
    config = {
        **config,
        "classifiers": {config["classifier"]: config["params"]},
        "use_tabpfn": False,
    }
    # Only TabPFN uses the GPU; scikit-learn classifiers ignore --device.
    runtime = resolve_runtime(args.device if config["classifier"] == "tabpfn" else "cpu")
    if config["classifier"] == "tabpfn":
        config["tabpfn"] = {**config["tabpfn"], "device": args.device}
    seed_everything(config["seed"])
    output_dir = start_run(args.output_dir)
    (output_dir / "selection").mkdir()

    main_backbone = json.loads((args.e1_run / "metrics.json").read_text())["main_backbone"]
    samples = load_samples(args.data_dir)
    rows = np.arange(len(samples))
    if args.smoke:
        rows = smoke_subset(samples, config["rows_per_class_split"], config["seed"])
    samples = samples.iloc[rows].reset_index(drop=True)
    y = samples["y"].to_numpy()
    groups = samples["group_id"].to_numpy()
    parts = split_indices(samples)
    test = parts["pad_test"]
    y_test, g_test = y[test], groups[test]
    n_boot, seed = config["bootstrap"], config["seed"]
    metrics: dict = {"classifier": config["classifier"], "main_backbone": main_backbone}

    # H3: the E1 models of every backbone with the same classifier family.
    preds: dict[tuple[str, str], np.ndarray] = {}
    h3: dict = {"backbones": {}, "pairs": {}}
    e1_fields = CLINICAL_SETS[config["e1_clinical"]]
    for backbone in config["backbones"]:
        print(f"== {backbone}", flush=True)
        x = design_matrix(samples, load_features(args.data_dir, backbone)[rows], e1_fields)
        entry = {}
        for domain in ("source", "target"):
            path = output_dir / "selection" / f"h3__{backbone}__{domain}.csv"
            summary, model = fit_and_predict(
                x, y, groups, parts, domain, e1_fields, config, config["pca_dims"], path
            )
            entry[f"{domain}_selection"] = summary
            if args.evaluate_test:
                preds[(backbone, domain)] = model_proba(model, x.iloc[test]).argmax(1)
        if args.evaluate_test:
            entry["pad_test"] = test_report(
                y_test,
                g_test,
                {d: preds[(backbone, d)] for d in ("source", "target")},
                [("target", "source")],
                n_boot,
                seed,
            )
        h3["backbones"][backbone] = entry

    def ba(idx, backbone, domain):
        return classification_metrics(y_test[idx], preds[(backbone, domain)][idx])[
            "balanced_accuracy"
        ]

    if args.evaluate_test:
        for a, b in combinations(config["backbones"], 2):

            def statistic(idx, a=a, b=b):
                drop_a = ba(idx, a, "target") - ba(idx, a, "source")
                drop_b = ba(idx, b, "target") - ba(idx, b, "source")
                return {"drop_difference": drop_a - drop_b}

            h3["pairs"][f"{a} - {b}"] = bootstrap(statistic, len(test), g_test, n_boot, seed)
    metrics["h3"] = h3

    # E2: image against image+clinical with the same classifier family.
    image = load_features(args.data_dir, main_backbone)[rows]
    sharpness = samples["sharpness"].to_numpy()
    threshold = float(np.quantile(sharpness[parts["pad_train"]], config["sharpness_quantile"]))
    sharp = sharpness[test] >= threshold
    e2: dict = {"sharpness_threshold": threshold}
    for setting, spec in config["e2_settings"].items():
        print(f"== E2 {setting}", flush=True)
        entry: dict = {"inputs": {}}
        e2_preds = {}
        for name in ("image", "image+clinical"):
            fields = CLINICAL_SETS[spec["clinical"]] if name == "image+clinical" else ()
            x = design_matrix(samples, image, fields)
            path = output_dir / "selection" / f"e2__{setting}__{name.replace('+', '_')}.csv"
            summary, model = fit_and_predict(
                x, y, groups, parts, spec["domain"], fields, config, config["pca_dims"], path
            )
            entry["inputs"][name] = summary
            if args.evaluate_test:
                e2_preds[name] = model_proba(model, x.iloc[test]).argmax(1)
        if args.evaluate_test:
            subsets = {"all": np.arange(len(test)), "sharp": np.flatnonzero(sharp)}
            subsets["blurry"] = np.flatnonzero(~sharp)
            entry["pad_test"] = {
                subset: test_report(
                    y_test[idx],
                    g_test[idx],
                    {name: p[idx] for name, p in e2_preds.items()},
                    [("image+clinical", "image")],
                    n_boot,
                    seed,
                )
                for subset, idx in subsets.items()
            }

            def gain(rows, e2_preds=e2_preds):
                a = classification_metrics(y_test[rows], e2_preds["image+clinical"][rows])
                b = classification_metrics(y_test[rows], e2_preds["image"][rows])
                return a["balanced_accuracy"] - b["balanced_accuracy"]

            def interaction(idx, gain=gain):
                return {"blurry_minus_sharp": gain(idx[~sharp[idx]]) - gain(idx[sharp[idx]])}

            entry["interaction"] = bootstrap(interaction, len(test), g_test, n_boot, seed)
        e2[setting] = entry
    metrics["e2"] = e2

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
