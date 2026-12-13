"""Follow-up analyses on the stored predictions of a tagged run; no model is refitted.

--data-dir is a train_domain_shift.py run made with --evaluate-test; --clinical-run is the
train_clinical.py run made from the same features with --evaluate-test. Analyses:
  * ack_scc: recall of the merged AK/SCC class on PAD-UFES-20 test, split by original label
    (ACK, SCC), for every E1 model;
  * e2_interaction: gain of image+clinical over image on blurry minus on sharp test images;
  * calibration_size: E3 scenario S3 calibrated on random subsets of PAD-UFES-20 calib
    patients, scored on the full PAD-UFES-20 test set;
  * clean_ham_calibration: S1 and S2 calibrated on half of HAM10000 test (split by lesion),
    a set never used for model selection, and scored on the other half (S1) and on
    PAD-UFES-20 test (S2).
Every analysis reads the test sets, so --evaluate-test is required.
Output: metrics.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from skinshift.cli import base_parser, load_config, seed_everything, start_run, write_run_info
from skinshift.data.labels import CLASSES
from skinshift.evaluation.conformal import calibrate, predict_sets, set_statistics
from skinshift.evaluation.metrics import bootstrap, classification_metrics
from skinshift.experiment import save_json, split_indices, with_smoke
from skinshift.runtime import resolve_runtime

E1_MODELS = ("source", "source_prior", "target")


def spread(values: list[float]) -> dict[str, float]:
    """Mean and the 2.5th and 97.5th percentiles over repeated draws."""
    arr = np.asarray(values, float)
    low, high = np.percentile(arr, [2.5, 97.5])
    return {"mean": float(arr.mean()), "p2.5": float(low), "p97.5": float(high)}


def ack_scc(e1_dir: Path, backbones, samples, parts, config) -> dict:
    test = parts["pad_test"]
    original = samples["source_label"].to_numpy()[test]
    groups = samples["group_id"].to_numpy()[test]
    target_class = CLASSES.index("AK/SCC")
    result: dict = {"n_images": {k: int(np.sum(original == k)) for k in ("ACK", "SCC")}}
    for backbone in backbones:
        for model in E1_MODELS:
            pred = np.load(e1_dir / "predictions" / f"{backbone}__{model}.npy")[test].argmax(1)
            hit = pred == target_class

            def statistic(idx, hit=hit):
                out = {}
                for label in ("ACK", "SCC"):
                    rows = idx[original[idx] == label]
                    out[f"recall/{label}"] = float(hit[rows].mean()) if len(rows) else np.nan
                return out

            entry = bootstrap(statistic, len(test), groups, config["bootstrap"], config["seed"])
            for label in ("ACK", "SCC"):
                entry[f"correct/{label}"] = int(hit[original == label].sum())
            result[f"{backbone}/{model}"] = entry
    return result


def e2_interaction(clinical_dir: Path, samples, parts, config) -> dict:
    clinical = json.loads((clinical_dir / "metrics.json").read_text())
    threshold = clinical["sharpness_threshold"]
    test = parts["pad_test"]
    y = samples["y"].to_numpy()[test]
    groups = samples["group_id"].to_numpy()[test]
    sharp = samples["sharpness"].to_numpy()[test] >= threshold
    result: dict = {"sharpness_threshold": threshold, "n_sharp": int(sharp.sum())}
    for setting in clinical["settings"]:
        pred = {
            name: np.load(clinical_dir / "predictions" / f"{setting}__{name}.npy")[test].argmax(1)
            for name in ("image", "image_clinical")
        }

        def gain(rows, pred=pred):
            a = classification_metrics(y[rows], pred["image_clinical"][rows])
            b = classification_metrics(y[rows], pred["image"][rows])
            return a["balanced_accuracy"] - b["balanced_accuracy"]

        def statistic(idx, gain=gain):
            g_sharp, g_blurry = gain(idx[sharp[idx]]), gain(idx[~sharp[idx]])
            return {
                "gain_sharp": g_sharp,
                "gain_blurry": g_blurry,
                "blurry_minus_sharp": g_blurry - g_sharp,
            }

        result[setting] = bootstrap(
            statistic, len(test), groups, config["bootstrap"], config["seed"]
        )
    return result


def calibration_size(probs, samples, parts, config) -> dict:
    rng = np.random.default_rng(config["seed"])
    y = samples["y"].to_numpy()
    groups = samples["group_id"].to_numpy()
    cal, test = parts["pad_calib"], parts["pad_test"]
    patients = np.unique(groups[cal])
    sizes = [n for n in config["calibration_patients"] if n < len(patients)] + [len(patients)]
    result: dict = {"n_patients_available": int(len(patients))}
    for n in sizes:
        repeats = config["repeats"] if n < len(patients) else 1
        draws: dict[str, list[float]] = {}
        for _ in range(repeats):
            chosen = rng.choice(patients, size=n, replace=False)
            cal_idx = cal[np.isin(groups[cal], chosen)]
            draws.setdefault("n_images", []).append(len(cal_idx))
            for score in config["scores"]:
                limits = calibrate(probs[cal_idx], y[cal_idx], config["alpha"], score)
                stats = set_statistics(predict_sets(probs[test], limits, score), y[test])
                draws.setdefault(f"{score}/coverage", []).append(stats["coverage"])
                draws.setdefault(f"{score}/avg_set_size", []).append(stats["avg_set_size"])
        entry = {key: spread(values) for key, values in draws.items()}
        for score in config["scores"]:
            covered = np.asarray(draws[f"{score}/coverage"]) >= 1 - config["alpha"]
            entry[f"{score}/share_at_target"] = float(covered.mean())
        entry["repeats"] = repeats
        result[str(n)] = entry
    return result


def clean_ham_calibration(probs, samples, parts, config) -> dict:
    rng = np.random.default_rng(config["seed"])
    y = samples["y"].to_numpy()
    groups = samples["group_id"].to_numpy()
    ham, pad = parts["ham_test"], parts["pad_test"]
    lesions = np.unique(groups[ham])
    draws: dict[str, list[float]] = {}
    for _ in range(config["repeats"]):
        half = rng.choice(lesions, size=len(lesions) // 2, replace=False)
        in_half = np.isin(groups[ham], half)
        cal_idx, held_out = ham[in_half], ham[~in_half]
        for score in config["scores"]:
            limits = calibrate(probs[cal_idx], y[cal_idx], config["alpha"], score)
            for name, idx in (("S1", held_out), ("S2", pad)):
                stats = set_statistics(predict_sets(probs[idx], limits, score), y[idx])
                draws.setdefault(f"{score}/{name}/coverage", []).append(stats["coverage"])
                draws.setdefault(f"{score}/{name}/avg_set_size", []).append(stats["avg_set_size"])
    return {
        "repeats": config["repeats"],
        "n_lesions": int(len(lesions)),
        **{key: spread(values) for key, values in draws.items()},
    }


def main() -> None:
    parser = base_parser(__doc__, selects_models=True)
    parser.add_argument("--clinical-run", type=Path, required=True)
    args = parser.parse_args()
    raw_config = load_config(args.config)
    config = with_smoke(raw_config, args.smoke)
    runtime = resolve_runtime("cpu")  # No PyTorch work here; --device is accepted and ignored.
    seed_everything(config["seed"])
    if not args.evaluate_test:
        raise SystemExit("These analyses are defined on the test sets; pass --evaluate-test.")
    output_dir = start_run(args.output_dir)

    e1 = json.loads((args.data_dir / "metrics.json").read_text())
    samples = pd.read_csv(args.data_dir / "samples.csv", low_memory=False)
    parts = split_indices(samples)
    backbone = e1["main_backbone"]
    probs = np.load(args.data_dir / "predictions" / f"{backbone}__source.npy")
    conformal = config["conformal"]

    metrics = {
        "main_backbone": backbone,
        "ack_scc": ack_scc(args.data_dir, e1["backbones"], samples, parts, config),
        "e2_interaction": e2_interaction(args.clinical_run, samples, parts, config),
        "calibration_size": calibration_size(probs, samples, parts, {**config, **conformal}),
        "clean_ham_calibration": clean_ham_calibration(
            probs, samples, parts, {**config, **conformal}
        ),
    }
    save_json(output_dir / "metrics.json", metrics)
    write_run_info(
        output_dir,
        args,
        raw_config,
        runtime,
        [
            args.data_dir / "metrics.json",
            args.data_dir / "samples.csv",
            args.clinical_run / "metrics.json",
        ],
    )


if __name__ == "__main__":
    main()
