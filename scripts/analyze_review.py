"""Answers to review points, from the stored E1 predictions plus one small refit.

--data-dir is a train_domain_shift.py run made with --evaluate-test, --features-dir the
extract_features.py run it used. Three analyses, all exploratory:
  * triage: sensitivity of every E1 model, from the top label, split into cancers (BCC, MEL
    and the SCC images of AK/SCC) and actinic keratoses (the ACK images of AK/SCC);
  * robustness: balanced accuracy of each source model on the HAM10000 test set minus that on
    the PAD-UFES-20 test set, with independent group bootstraps of the two test sets, and the
    paired differences of this gap between backbones;
  * budget: the same labelled smartphone images used two ways. The source model of the main
    backbone is recalibrated (LAC) on PAD-UFES-20 calib, as in S3. Alternatively a target
    model is trained on a random share of the calib patients and calibrated on the rest. Its
    configuration is the one selected for the E1 target model. Test coverage, set size and
    balanced accuracy are averaged over random patient splits.
Every analysis reads the test set, so --evaluate-test is required.
Output: metrics.json.
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from skinshift.cli import base_parser, load_config, seed_everything, start_run, write_run_info
from skinshift.data.labels import CLASSES
from skinshift.evaluation.conformal import calibrate, predict_sets, set_statistics
from skinshift.evaluation.metrics import (
    bootstrap,
    classification_metrics,
    group_bootstrap_indices,
    summarize,
)
from skinshift.experiment import save_json, split_indices, with_smoke
from skinshift.features.tabular import CLINICAL_SETS, design_matrix, load_features, load_samples
from skinshift.models.classifiers import Candidate
from skinshift.models.selection import build_model, fit_model, model_proba
from skinshift.runtime import resolve_runtime

MALIGNANT = np.array([name in ("AK/SCC", "BCC", "MEL") for name in CLASSES])
E1_MODELS = ("source", "source_prior", "target")


def ba(y: np.ndarray, pred: np.ndarray) -> float:
    return classification_metrics(y, pred)["balanced_accuracy"]


def main() -> None:
    parser = base_parser(__doc__, selects_models=True)
    parser.add_argument("--features-dir", type=Path, required=True)
    args = parser.parse_args()
    raw_config = load_config(args.config)
    config = with_smoke(raw_config, args.smoke)
    runtime = resolve_runtime("cpu")  # Only scikit-learn models; --device is accepted and ignored.
    seed_everything(config["seed"])
    if not args.evaluate_test:
        raise SystemExit("These analyses are defined on the test set; pass --evaluate-test.")
    output_dir = start_run(args.output_dir)

    e1 = json.loads((args.data_dir / "metrics.json").read_text())
    samples = load_samples(args.features_dir)
    stored = pd.read_csv(args.data_dir / "samples.csv", usecols=["image_id"], low_memory=False)
    if not stored["image_id"].equals(samples["image_id"]):
        raise ValueError("The feature run and the E1 run list different samples.")
    parts = split_indices(samples)
    y = samples["y"].to_numpy()
    groups = samples["group_id"].to_numpy()
    source_label = samples["source_label"].to_numpy()
    test, ham_test = parts["pad_test"], parts["ham_test"]
    y_test, g_test = y[test], groups[test]
    n_boot, seed = config["bootstrap"], config["seed"]

    def load(backbone, model):
        return np.load(args.data_dir / "predictions" / f"{backbone}__{model}.npy")

    # Triage split into cancers and actinic keratoses.
    ack = source_label[test] == "ACK"
    cancer = MALIGNANT[y_test] & ~ack
    triage: dict = {"n_cancer": int(cancer.sum()), "n_ack": int(ack.sum())}
    for b in e1["backbones"]:
        for model in E1_MODELS:
            called = MALIGNANT[load(b, model)[test].argmax(1)]

            def statistic(idx, called=called):
                can, ak = idx[cancer[idx]], idx[ack[idx]]
                return {
                    "sensitivity_cancer": float(called[can].mean()) if len(can) else np.nan,
                    "sensitivity_ack": float(called[ak].mean()) if len(ak) else np.nan,
                }

            entry = bootstrap(statistic, len(test), g_test, n_boot, seed)
            entry["counts"] = {
                "cancer_detected": int(called[cancer].sum()),
                "ack_detected": int(called[ack].sum()),
            }
            triage[f"{b}/{model}"] = entry

    # Source-model gap between the two test sets.
    pred = {b: load(b, "source").argmax(1) for b in e1["backbones"]}
    ham_draws = group_bootstrap_indices(groups[ham_test], n_boot, seed)
    pad_draws = group_bootstrap_indices(g_test, n_boot, seed + 1)

    def gap(b, h_idx, p_idx):
        return ba(y[ham_test][h_idx], pred[b][ham_test][h_idx]) - ba(
            y_test[p_idx], pred[b][test][p_idx]
        )

    full_h, full_p = np.arange(len(ham_test)), np.arange(len(test))
    draws = {
        b: np.array([gap(b, h, p) for h, p in zip(ham_draws, pad_draws, strict=True)]) for b in pred
    }
    robustness: dict = {"backbones": {}, "pairs": {}}
    for b in pred:
        robustness["backbones"][b] = {
            "ham_test": ba(y[ham_test], pred[b][ham_test]),
            "pad_test": ba(y_test, pred[b][test]),
            "gap": summarize(gap(b, full_h, full_p), draws[b]),
        }
    for a, b in combinations(pred, 2):
        point = gap(a, full_h, full_p) - gap(b, full_h, full_p)
        robustness["pairs"][f"{a} - {b}"] = summarize(point, draws[a] - draws[b])

    # Same labelled images: recalibrate the source model or train a target model.
    backbone = e1["main_backbone"]
    fields = CLINICAL_SETS[config["clinical"]]
    chosen = e1["backbones"][backbone]["target_selection"]
    candidate = Candidate(chosen["classifier"], chosen["params"], chosen["pca_dim"])
    x = design_matrix(samples, load_features(args.features_dir, backbone), fields)
    cal = parts["pad_calib"]
    source_probs = load(backbone, "source")
    alpha, rng = config["alpha"], np.random.default_rng(seed)

    def conformal(probs, cal_rows):
        limits = calibrate(probs[cal_rows], y[cal_rows], alpha, "lac")
        sets = predict_sets(probs[test], limits, "lac")
        stats = set_statistics(sets, y_test)
        flagged = sets[:, MALIGNANT].any(axis=1)
        return {
            "coverage": stats["coverage"],
            "avg_set_size": stats["avg_set_size"],
            "flag_specificity": float((~flagged[~MALIGNANT[y_test]]).mean()),
        }

    budget: dict = {
        "backbone": backbone,
        "target_candidate": candidate.key(),
        "n_images": int(len(cal)),
        "n_patients": int(np.unique(groups[cal]).size),
        "source_all_calib": conformal(source_probs, cal),
        "splits": {},
    }
    patients = np.unique(groups[cal])
    for share in config["train_shares"]:
        rows = []
        for _ in range(config["repeats"]):
            chosen_patients = rng.choice(patients, int(round(share * len(patients))), replace=False)
            in_train = np.isin(groups[cal], chosen_patients)
            fit_rows, cal_rows = cal[in_train], cal[~in_train]
            if np.unique(y[fit_rows]).size < len(CLASSES):
                continue
            model = build_model(candidate, x.columns, fields, seed)
            fit_model(model, x.iloc[fit_rows], y[fit_rows])
            probs = np.zeros((len(samples), len(CLASSES)))
            probs[test] = model_proba(model, x.iloc[test])
            probs[cal_rows] = model_proba(model, x.iloc[cal_rows])
            target = conformal(probs, cal_rows)
            target["balanced_accuracy"] = ba(y_test, probs[test].argmax(1))
            source = conformal(source_probs, cal_rows)
            rows.append(
                {**{f"target/{k}": v for k, v in target.items()}}
                | {f"source/{k}": v for k, v in source.items()}
                | {"n_train": int(len(fit_rows)), "n_calib": int(len(cal_rows))}
            )
        table = pd.DataFrame(rows)
        budget["splits"][str(share)] = {
            "repeats": int(len(table)),
            **{
                col: {
                    "mean": float(table[col].mean()),
                    "p2.5": float(table[col].quantile(0.025)),
                    "p97.5": float(table[col].quantile(0.975)),
                }
                for col in table.columns
            },
        }

    save_json(
        output_dir / "metrics.json",
        {"triage": triage, "robustness": robustness, "budget": budget},
    )
    write_run_info(
        output_dir,
        args,
        raw_config,
        runtime,
        [args.data_dir / "metrics.json", args.data_dir / "samples.csv"],
    )


if __name__ == "__main__":
    main()
