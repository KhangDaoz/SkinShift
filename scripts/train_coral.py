"""CORAL: align HAM10000 image features to PAD-UFES-20 before training the source model.

--data-dir is an extract_features.py run. For every backbone, HAM10000 image features are
standardized with the HAM10000 train statistics, whitened with the HAM10000 train covariance
and recoloured with the covariance of PAD-UFES-20 train, whose labels are not used
(Sun et al., 2016). Both covariances are standardized and regularized with the identity, as
in the original method. PAD-UFES-20 features are only standardized with their own train
statistics. A logistic regression source model is then selected on aligned HAM10000
validation and fitted on aligned HAM10000 train, exactly as in train_fixed_head.py. The same
pipeline without alignment is fitted alongside, so the effect of CORAL is a paired difference.
With --evaluate-test both are scored on the PAD-UFES-20 test set.
Output: metrics.json, selection/*.csv.
"""

import numpy as np

from skinshift.cli import base_parser, load_config, seed_everything, start_run, write_run_info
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


def _matrix_power(cov: np.ndarray, power: float) -> np.ndarray:
    values, vectors = np.linalg.eigh(cov)
    return (vectors * np.clip(values, 1e-12, None) ** power) @ vectors.T


def coral(
    image: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    source_fit: np.ndarray,
    target_fit: np.ndarray,
    reg: float,
) -> np.ndarray:
    """Image features with source rows aligned to the target covariance.

    source and target are row positions of the two domains; *_fit are the training rows
    whose statistics define the alignment.
    """
    out = image.astype(np.float64).copy()
    for rows, fit in ((source, source_fit), (target, target_fit)):
        mean, std = image[fit].mean(0), image[fit].std(0) + 1e-6
        out[rows] = (image[rows] - mean) / std
    eye = np.eye(image.shape[1])
    cov_s = np.cov(out[source_fit], rowvar=False) + reg * eye
    cov_t = np.cov(out[target_fit], rowvar=False) + reg * eye
    out[source] = out[source] @ _matrix_power(cov_s, -0.5) @ _matrix_power(cov_t, 0.5)
    return out


def main() -> None:
    args = base_parser(__doc__, selects_models=True).parse_args()
    raw_config = load_config(args.config)
    config = with_smoke(raw_config, args.smoke)
    config = {
        **config,
        "classifiers": {config["classifier"]: config["params"]},
        "use_tabpfn": False,
    }
    runtime = resolve_runtime("cpu")  # Only scikit-learn models; --device is accepted and ignored.
    seed_everything(config["seed"])
    output_dir = start_run(args.output_dir)
    (output_dir / "selection").mkdir()

    samples = load_samples(args.data_dir)
    rows = np.arange(len(samples))
    if args.smoke:
        rows = smoke_subset(samples, config["rows_per_class_split"], config["seed"])
    samples = samples.iloc[rows].reset_index(drop=True)
    y = samples["y"].to_numpy()
    groups = samples["group_id"].to_numpy()
    parts = split_indices(samples)
    test = parts["pad_test"]
    source = np.flatnonzero(samples["dataset"].to_numpy() == "HAM10000")
    target = np.flatnonzero(samples["dataset"].to_numpy() == "PAD-UFES-20")
    fields = CLINICAL_SETS[config["clinical"]]

    metrics: dict = {"classifier": config["classifier"], "reg": config["reg"], "backbones": {}}
    for backbone in config["backbones"]:
        print(f"== {backbone}", flush=True)
        raw = load_features(args.data_dir, backbone)[rows]
        aligned = coral(raw, source, target, parts["ham_train"], parts["pad_train"], config["reg"])
        entry: dict = {}
        preds = {}
        for name, image in (("plain", raw), ("coral", aligned)):
            x = design_matrix(samples, image, fields)
            table, model = select_and_fit(
                x, y, groups, parts, "source", fields, config, config["pca_dims"]
            )
            table.to_csv(output_dir / "selection" / f"{backbone}__{name}.csv", index=False)
            entry[f"{name}_selection"] = selection_summary(table)
            print(f"   {name}: {table.iloc[0]['key']} BA={table.iloc[0]['balanced_accuracy']:.4f}")
            if args.evaluate_test:
                preds[name] = model_proba(model, x.iloc[test]).argmax(1)
        if args.evaluate_test:
            entry["pad_test"] = test_report(
                y[test],
                groups[test],
                preds,
                [("coral", "plain")],
                config["bootstrap"],
                config["seed"],
            )
        metrics["backbones"][backbone] = entry

    save_json(output_dir / "metrics.json", metrics)
    write_run_info(output_dir, args, raw_config, runtime, [args.data_dir / "samples.csv"])


if __name__ == "__main__":
    main()
