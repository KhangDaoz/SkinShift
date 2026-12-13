"""E3: coverage of split conformal prediction under domain shift (P3).

Uses the shift model (trained on HAM10000) of the main backbone, copied by
collect_domain_shift.py. Four scenarios, written calibration / test:
HAM val / HAM test, HAM val / PAD test, PAD calib / PAD test, Mondrian PAD calib / PAD test.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from skinshift.data.common import CLASSES
from skinshift.evaluation import conformal
from skinshift.evaluation.metrics import group_index
from skinshift.evaluation.results import proba
from skinshift.runtime import base_parser, find_input, load_config, start_run, write_json

SCENARIOS = {
    "ham_val/ham_test": (("ham10000", "val"), ("ham10000", "test"), False),
    "ham_val/pad_test": (("ham10000", "val"), ("pad_ufes20", "test"), False),
    "pad_calib/pad_test": (("pad_ufes20", "calib"), ("pad_ufes20", "test"), False),
    "mondrian_pad_calib/pad_test": (("pad_ufes20", "calib"), ("pad_ufes20", "test"), True),
}


def rows(frame: pd.DataFrame, domain: str, split: str) -> pd.DataFrame:
    return frame[(frame["split"] == split) & frame["id"].str.startswith(f"{domain}/")]


def bootstrap(sets: np.ndarray, y: np.ndarray, groups: np.ndarray, n: int, seed: int) -> dict:
    """Group bootstrap CI of coverage and average set size on the test rows."""
    members = group_index(groups)
    rng = np.random.default_rng(seed)
    cov, size = [], []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        cov.append(sets[idx, y[idx]].mean())
        size.append(sets[idx].sum(axis=1).mean())
    return {
        "coverage_ci": np.percentile(cov, [2.5, 97.5]).tolist(),
        "avg_set_size_ci": np.percentile(size, [2.5, 97.5]).tolist(),
    }


def main() -> None:
    args = base_parser(__doc__, evaluate_test=True).parse_args()
    config = load_config(args.config, args.smoke)
    main_file = find_input(args.inputs, "main_backbone.json")
    main = json.loads(main_file.read_text())
    pred_file = find_input(args.inputs, f"chosen/{main['backbone']}/shift.csv")
    log = start_run(args, config, inputs=[main_file, pred_file])
    if not args.evaluate_test:
        log.info("E3 only evaluates on test sets; pass --evaluate-test. Done")
        return
    frame = pd.read_csv(pred_file, dtype={"group": str})
    alpha = float(config["alpha"])
    metrics = {"backbone": main["backbone"], "classifier": main["classifier"], "alpha": alpha}
    curves = []
    for score in config["scores"]:
        for name, ((cd, cs), (td, ts), mondrian) in SCENARIOS.items():
            cal, test = rows(frame, cd, cs), rows(frame, td, ts)
            y_cal, y_test = cal["label"].to_numpy(), test["label"].to_numpy()
            thresholds = conformal.calibrate(proba(cal), y_cal, alpha, score, mondrian)
            sets = conformal.predict_sets(proba(test), thresholds, score)
            result = conformal.evaluate_sets(sets, y_test, CLASSES)
            result.update(
                bootstrap(
                    sets,
                    y_test,
                    test["group"].to_numpy(),
                    int(config["n_boot"]),
                    int(config["seed"]),
                )
            )
            result["n_calibration"] = int(len(cal))
            result["calibration_counts"] = np.bincount(y_cal, minlength=len(CLASSES)).tolist()
            result["thresholds"] = [float(t) for t in thresholds]
            metrics[f"{score}/{name}"] = result
            log.info(
                "%s %s: coverage %.3f, size %.2f",
                score,
                name,
                result["coverage"],
                result["avg_set_size"],
            )
            for a in config["alpha_curve"]:
                th = conformal.calibrate(proba(cal), y_cal, a, score, mondrian)
                s = conformal.evaluate_sets(
                    conformal.predict_sets(proba(test), th, score), y_test, CLASSES
                )
                curves.append(
                    {
                        "score": score,
                        "scenario": name,
                        "alpha": a,
                        "coverage": s["coverage"],
                        "avg_set_size": s["avg_set_size"],
                    }
                )
    out = args.output_dir
    write_json(out / "metrics.json", metrics)
    curve = pd.DataFrame(curves)
    curve.to_csv(out / "alpha_curve.csv", index=False)
    (out / "figures").mkdir(exist_ok=True)
    fig, axes = plt.subplots(
        1,
        len(config["scores"]),
        figsize=(5 * len(config["scores"]), 3.6),
        squeeze=False,
        sharey=True,
    )
    for ax, score in zip(axes[0], config["scores"], strict=True):
        for name in SCENARIOS:
            part = curve[(curve["score"] == score) & (curve["scenario"] == name)]
            ax.plot(1 - part["alpha"], part["coverage"], marker="o", label=name)
        lim = [1 - max(config["alpha_curve"]), 1 - min(config["alpha_curve"])]
        ax.plot(lim, lim, "k--", lw=1, label="target")
        ax.set_title(score.upper())
        ax.set_xlabel("Target coverage 1 - alpha")
    axes[0][0].set_ylabel("Empirical coverage")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figures" / "e3_coverage.png", dpi=150)
    plt.close(fig)
    log.info("Done")


if __name__ == "__main__":
    main()
