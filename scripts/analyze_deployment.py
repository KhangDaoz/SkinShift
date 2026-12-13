"""Deployment questions on the stored E1 predictions: target-model conformal sets and triage.

--data-dir is a train_domain_shift.py run made with --evaluate-test. Two analyses on the
PAD-UFES-20 test set:
  * conformal: split conformal sets of the main backbone's source model (S3) and target model,
    both calibrated on PAD-UFES-20 calib, which neither model saw during training or
    selection. Besides coverage and set size it reports how often a set flags a lesion as
    malignant or premalignant, i.e. holds at least one of AK/SCC, BCC and MEL. On
    true MEL images, distinguish exact label coverage from any such flag;
  * triage: sensitivity for malignant or premalignant lesions (true class AK/SCC, BCC or MEL
    predicted as any of these) and specificity for benign lesions (BKL/SEK, NEV predicted as
    benign), for every E1 model.
Every analysis reads the test set, so --evaluate-test is required.
Output: metrics.json.
"""

import json

import numpy as np
import pandas as pd

from skinshift.cli import base_parser, load_config, seed_everything, start_run, write_run_info
from skinshift.data.labels import CLASSES
from skinshift.evaluation.conformal import calibrate, class_coverage, predict_sets, set_statistics
from skinshift.evaluation.metrics import bootstrap
from skinshift.experiment import save_json, split_indices, with_smoke
from skinshift.runtime import resolve_runtime

MALIGNANT = np.array([name in ("AK/SCC", "BCC", "MEL") for name in CLASSES])
MEL = CLASSES.index("MEL")
E1_MODELS = ("source", "source_prior", "target")


def main() -> None:
    args = base_parser(__doc__, selects_models=True).parse_args()
    raw_config = load_config(args.config)
    config = with_smoke(raw_config, args.smoke)
    runtime = resolve_runtime("cpu")  # No PyTorch work here; --device is accepted and ignored.
    seed_everything(config["seed"])
    if not args.evaluate_test:
        raise SystemExit("These analyses are defined on the test set; pass --evaluate-test.")
    output_dir = start_run(args.output_dir)

    e1 = json.loads((args.data_dir / "metrics.json").read_text())
    samples = pd.read_csv(args.data_dir / "samples.csv", low_memory=False)
    parts = split_indices(samples)
    y = samples["y"].to_numpy()
    groups = samples["group_id"].to_numpy()
    cal, test = parts["pad_calib"], parts["pad_test"]
    y_test, g_test = y[test], groups[test]
    malignant = MALIGNANT[y_test]
    melanoma = y_test == MEL
    n_boot, seed = config["bootstrap"], config["seed"]
    inputs = {args.data_dir / "metrics.json", args.data_dir / "samples.csv"}

    def load(backbone, model):
        path = args.data_dir / "predictions" / f"{backbone}__{model}.npy"
        inputs.add(path)
        return np.load(path)

    backbone = e1["main_backbone"]
    conformal: dict = {"backbone": backbone, "alpha": config["alpha"]}
    for model in ("source", "target"):
        probs = load(backbone, model)
        for score in config["scores"]:
            for mondrian in (False, True):
                limits = calibrate(probs[cal], y[cal], config["alpha"], score, mondrian)
                sets = predict_sets(probs[test], limits, score)
                flagged = sets[:, MALIGNANT].any(axis=1)

                def statistic(idx, sets=sets, flagged=flagged):
                    stats = set_statistics(sets[idx], y_test[idx])
                    per_class = class_coverage(sets[idx], y_test[idx], len(CLASSES))
                    for k, name in enumerate(CLASSES):
                        stats[f"coverage/{name}"] = float(per_class[k])
                    mal, ben = idx[malignant[idx]], idx[~malignant[idx]]
                    stats["flag_sensitivity"] = float(flagged[mal].mean()) if len(mal) else np.nan
                    mel = idx[melanoma[idx]]
                    stats["flag_sensitivity/MEL"] = (
                        float(flagged[mel].mean()) if len(mel) else np.nan
                    )
                    stats["flag_specificity"] = (
                        float((~flagged[ben]).mean()) if len(ben) else np.nan
                    )
                    return stats

                name = f"{model}/{score}/{'mondrian' if mondrian else 'marginal'}"
                conformal[name] = bootstrap(statistic, len(test), g_test, n_boot, seed)
                # Image counts on the original test set, not on bootstrap resamples.
                conformal[name]["mel_counts"] = {
                    "n_images": int(melanoma.sum()),
                    "n_patients": int(np.unique(g_test[melanoma]).size),
                    "covered": int(sets[melanoma, MEL].sum()),
                    "flagged": int(flagged[melanoma].sum()),
                    "flagged_without_mel": int((melanoma & flagged & ~sets[:, MEL]).sum()),
                    "unflagged": int((melanoma & ~flagged).sum()),
                }

    triage: dict = {"n_malignant": int(malignant.sum()), "n_benign": int((~malignant).sum())}
    for b in e1["backbones"]:
        for model in E1_MODELS:
            called = MALIGNANT[load(b, model)[test].argmax(1)]

            def statistic(idx, called=called):
                mal, ben = idx[malignant[idx]], idx[~malignant[idx]]
                return {
                    "sensitivity": float(called[mal].mean()) if len(mal) else np.nan,
                    "specificity": float((~called[ben]).mean()) if len(ben) else np.nan,
                }

            triage[f"{b}/{model}"] = bootstrap(statistic, len(test), g_test, n_boot, seed)

    save_json(output_dir / "metrics.json", {"conformal": conformal, "triage": triage})
    write_run_info(
        output_dir,
        args,
        raw_config,
        runtime,
        sorted(inputs),
    )


if __name__ == "__main__":
    main()
