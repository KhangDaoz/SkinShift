"""Model selection per backbone and experiment E1: performance drop from HAM10000 to PAD-UFES-20.

--data-dir is an extract_features.py run. For every backbone the script selects and fits
  * a source model on HAM10000 (selected on HAM10000 validation), and
  * a target reference model on PAD-UFES-20 train (selected by group cross-validation).
With --evaluate-test it scores both on the PAD-UFES-20 test set, plus the source model after
prior shift adjustment, and reports the paired drop with group bootstrap intervals.
Output: metrics.json, selection/*.csv, predictions/*.npy, models/*.joblib, figures/.
"""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from skinshift.cli import base_parser, load_config, seed_everything, start_run, write_run_info
from skinshift.data.labels import CLASSES
from skinshift.evaluation.metrics import classification_metrics
from skinshift.evaluation.prior_shift import adjust_to_prior, class_prior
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
from skinshift.models.classifiers import BALANCED
from skinshift.models.selection import build_model, candidate_from_row, fit_model, model_proba
from skinshift.runtime import resolve_runtime


def learning_curve(x, y, parts, row, fields, config) -> dict:
    """Balanced accuracy of the chosen source configuration trained on growing HAM10000 subsets."""
    rng = np.random.default_rng(config["seed"])
    train = parts["ham_train"]
    candidate = candidate_from_row(row)
    curve = {"fraction": [], "n_train": [], "train": [], "val": []}
    for fraction in config["learning_curve_fractions"]:
        size = max(len(np.unique(y[train])) * 5, int(round(fraction * len(train))))
        subset = np.sort(rng.choice(train, size=min(size, len(train)), replace=False))
        model = build_model(candidate, x.columns, fields, config["seed"], tabpfn=config["tabpfn"])
        fit_model(model, x.iloc[subset], y[subset])
        curve["fraction"].append(fraction)
        curve["n_train"].append(int(len(subset)))
        for name, idx in (("train", subset), ("val", parts["ham_val"])):
            pred = model_proba(model, x.iloc[idx]).argmax(1)
            curve[name].append(classification_metrics(y[idx], pred)["balanced_accuracy"])
    return curve


def main() -> None:
    args = base_parser(__doc__, selects_models=True).parse_args()
    raw_config = load_config(args.config)
    config = with_smoke(raw_config, args.smoke)
    runtime = resolve_runtime(args.device)
    if args.device == "cuda":
        config["tabpfn"] = {**config["tabpfn"], "device": "cuda"}
    seed_everything(config["seed"])
    output_dir = start_run(args.output_dir)
    for sub in ("selection", "predictions", "models", "figures"):
        (output_dir / sub).mkdir()

    samples = load_samples(args.data_dir)
    rows = np.arange(len(samples))
    if args.smoke:
        rows = smoke_subset(samples, config["rows_per_class_split"], config["seed"])
    samples = samples.iloc[rows].reset_index(drop=True)
    samples.to_csv(output_dir / "samples.csv", index=False)
    y = samples["y"].to_numpy()
    groups = samples["group_id"].to_numpy()
    parts = split_indices(samples)
    fields = CLINICAL_SETS[config["clinical"]]
    source_prior = class_prior(y[parts["ham_train"]], len(CLASSES))
    target_prior = class_prior(y[parts["pad_train"]], len(CLASSES))

    scored = ["ham_val", "pad_train", "pad_calib"]
    if args.evaluate_test:
        scored += ["ham_test", "pad_test"]
    scored_rows = np.concatenate([parts[name] for name in scored])

    metrics: dict = {
        "clinical_fields": list(fields),
        "priors": {"ham_train": source_prior.tolist(), "pad_train": target_prior.tolist()},
        "backbones": {},
    }
    source_tables = {}
    for backbone in config["backbones"]:
        print(f"== {backbone}", flush=True)
        x = design_matrix(samples, load_features(args.data_dir, backbone)[rows], fields)
        entry: dict = {}
        models = {}
        for domain in ("source", "target"):
            table, model = select_and_fit(
                x, y, groups, parts, domain, fields, config, config["pca_dims"]
            )
            table.to_csv(output_dir / "selection" / f"{backbone}__{domain}.csv", index=False)
            if domain == "source":
                source_tables[backbone] = table
            joblib.dump(model, output_dir / "models" / f"{backbone}__{domain}.joblib")
            models[domain] = model
            best = table.iloc[0]
            entry[f"{domain}_selection"] = selection_summary(table)
            print(f"   {domain}: {best['key']} BA={best['balanced_accuracy']:.4f}", flush=True)

        probs = {}
        for domain, model in models.items():
            full = np.full((len(samples), len(CLASSES)), np.nan)
            full[scored_rows] = model_proba(model, x.iloc[scored_rows])
            probs[domain] = full
        # A class-balanced model already predicts under a uniform prior, so the adjustment
        # starts from that prior; otherwise from the HAM10000 train frequencies.
        chosen = entry["source_selection"]["classifier"]
        effective = np.full(len(CLASSES), 1 / len(CLASSES)) if chosen in BALANCED else source_prior
        entry["source_effective_prior"] = effective.tolist()
        probs["source_prior"] = adjust_to_prior(probs["source"], effective, target_prior)
        for name, value in probs.items():
            np.save(output_dir / "predictions" / f"{backbone}__{name}.npy", value)

        val = parts["ham_val"]
        entry["ham_val"] = classification_metrics(y[val], probs["source"][val].argmax(1))
        if args.evaluate_test:
            test = parts["pad_test"]
            preds = {name: p[test].argmax(1) for name, p in probs.items()}
            entry["pad_test"] = test_report(
                y[test],
                groups[test],
                preds,
                [("target", "source"), ("target", "source_prior"), ("source_prior", "source")],
                config["bootstrap"],
                config["seed"],
            )
            ham_test = parts["ham_test"]
            entry["ham_test"] = test_report(
                y[ham_test],
                groups[ham_test],
                {"source": probs["source"][ham_test].argmax(1)},
                [],
                config["bootstrap"],
                config["seed"],
            )
        metrics["backbones"][backbone] = entry

    main_backbone = max(
        metrics["backbones"],
        key=lambda b: metrics["backbones"][b]["source_selection"]["balanced_accuracy"],
    )
    metrics["main_backbone"] = main_backbone
    print(f"Main backbone (HAM10000 validation): {main_backbone}")

    x = design_matrix(samples, load_features(args.data_dir, main_backbone)[rows], fields)
    curve = learning_curve(x, y, parts, source_tables[main_backbone].iloc[0], fields, config)
    metrics["learning_curve"] = {"backbone": main_backbone, **curve}
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(curve["n_train"], curve["train"], "o-", label="HAM10000 train")
    ax.plot(curve["n_train"], curve["val"], "s-", label="HAM10000 validation")
    ax.set_xlabel("Training images")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title(f"Learning curve, {main_backbone}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / "learning_curve.pdf")
    plt.close(fig)

    save_json(output_dir / "metrics.json", metrics)
    write_run_info(output_dir, args, raw_config, runtime, [args.data_dir / "samples.csv"])


if __name__ == "__main__":
    main()
