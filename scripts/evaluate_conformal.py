"""Experiment E3: does conformal coverage survive the switch from dermoscopy to smartphone?

--data-dir is a train_domain_shift.py run (needs predictions on test, so that run must have
used --evaluate-test). The HAM10000-trained model of the main backbone is calibrated and
tested in four scenarios (calibration set / test set):
  S1 HAM10000 val / HAM10000 test, S2 HAM10000 val / PAD-UFES-20 test,
  S3 PAD-UFES-20 calib / PAD-UFES-20 test, S4 as S3 with one threshold per class (Mondrian).
Without --evaluate-test only the thresholds are written.
Output: metrics.json, figures/coverage_vs_alpha.pdf.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from skinshift.cli import base_parser, load_config, seed_everything, start_run, write_run_info
from skinshift.data.labels import CLASSES
from skinshift.evaluation.conformal import calibrate, class_coverage, predict_sets, set_statistics
from skinshift.evaluation.metrics import bootstrap
from skinshift.experiment import save_json, split_indices, with_smoke
from skinshift.runtime import resolve_runtime

SCENARIOS = {
    "S1": ("ham_val", "ham_test", False),
    "S2": ("ham_val", "pad_test", False),
    "S3": ("pad_calib", "pad_test", False),
    "S4": ("pad_calib", "pad_test", True),
}


def main() -> None:
    args = base_parser(__doc__, selects_models=True).parse_args()
    raw_config = load_config(args.config)
    config = with_smoke(raw_config, args.smoke)
    runtime = resolve_runtime("cpu")  # No PyTorch work here; --device is accepted and ignored.
    seed_everything(config["seed"])
    output_dir = start_run(args.output_dir)
    (output_dir / "figures").mkdir()

    e1 = json.loads((args.data_dir / "metrics.json").read_text())
    backbone = e1["main_backbone"] if config["backbone"] == "main" else config["backbone"]
    samples = pd.read_csv(args.data_dir / "samples.csv", low_memory=False)
    probs = np.load(args.data_dir / "predictions" / f"{backbone}__{config['model']}.npy")
    y = samples["y"].to_numpy()
    groups = samples["group_id"].to_numpy()
    parts = split_indices(samples)
    alpha = config["alpha"]

    metrics: dict = {"backbone": backbone, "model": config["model"], "alpha": alpha}
    thresholds = {}
    for score in config["scores"]:
        for name, (cal, _, mondrian) in SCENARIOS.items():
            cal_idx = parts[cal]
            thresholds[f"{score}/{name}"] = calibrate(
                probs[cal_idx], y[cal_idx], alpha, score, mondrian
            ).tolist()
    metrics["thresholds"] = thresholds
    metrics["calibration_sizes"] = {
        cal: np.bincount(y[parts[cal]], minlength=len(CLASSES)).tolist()
        for cal in ("ham_val", "pad_calib")
    }

    if args.evaluate_test:
        results: dict = {}
        for score in config["scores"]:
            for name, (cal, test, mondrian) in SCENARIOS.items():
                cal_idx, test_idx = parts[cal], parts[test]
                if np.isnan(probs[test_idx]).any():
                    raise ValueError(
                        "The E1 run has no test predictions; rerun it with --evaluate-test."
                    )
                limits = np.asarray(thresholds[f"{score}/{name}"])
                sets = predict_sets(probs[test_idx], limits, score)
                labels = y[test_idx]

                def statistic(idx, sets=sets, labels=labels):
                    stats = set_statistics(sets[idx], labels[idx])
                    per_class = class_coverage(sets[idx], labels[idx], len(CLASSES))
                    for k, cls in enumerate(CLASSES):
                        stats[f"coverage/{cls}"] = float(per_class[k])
                    return stats

                results[f"{score}/{name}"] = {
                    "calibration": cal,
                    "test": test,
                    "mondrian": mondrian,
                    "n_test": int(len(test_idx)),
                    **bootstrap(
                        statistic,
                        len(test_idx),
                        groups[test_idx],
                        config["bootstrap"],
                        config["seed"],
                    ),
                    "set_size_counts": np.bincount(sets.sum(1), minlength=6).tolist(),
                }
        metrics["scenarios"] = results

        fig, axes = plt.subplots(1, len(config["scores"]), figsize=(9, 3.6), sharey=True)
        alphas = np.asarray(config["alpha_grid"])
        for ax, score in zip(np.atleast_1d(axes), config["scores"], strict=True):
            for name, (cal, test, mondrian) in SCENARIOS.items():
                covers = []
                for a in alphas:
                    limits = calibrate(probs[parts[cal]], y[parts[cal]], a, score, mondrian)
                    sets = predict_sets(probs[parts[test]], limits, score)
                    covers.append(set_statistics(sets, y[parts[test]])["coverage"])
                ax.plot(1 - alphas, covers, "o-", label=name)
            ax.plot([0.68, 0.97], [0.68, 0.97], "k--", lw=1, label="target")
            ax.set_title(score.upper())
            ax.set_xlabel("Target coverage $1-\\alpha$")
            ax.grid(alpha=0.3)
        np.atleast_1d(axes)[0].set_ylabel("Empirical coverage")
        np.atleast_1d(axes)[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "figures" / "coverage_vs_alpha.pdf")
        plt.close(fig)

    save_json(output_dir / "metrics.json", metrics)
    write_run_info(output_dir, args, raw_config, runtime, [args.data_dir / "metrics.json"])


if __name__ == "__main__":
    main()
