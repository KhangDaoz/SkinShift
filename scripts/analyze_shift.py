"""Sensitivity analyses of E1 predictions and calibration budgets."""

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit

from skinshift.data.common import CLASS_INDEX, CLASSES
from skinshift.data.loading import load_splits
from skinshift.evaluation.conformal import conformal_quantile, prediction_sets, true_label_scores
from skinshift.evaluation.results import PROBA_COLUMNS, proba
from skinshift.evaluation.sensitivity import (
    ba,
    ci,
    contrast,
    fit_lr,
    load_inputs,
    matrices,
    rate,
    read_aligned,
    select_lr,
    weights,
)
from skinshift.runtime import base_parser, finish_run, start_run, write_json

POS = [CLASS_INDEX[k] for k in ("AK/SCC", "BCC", "MEL")]


def _triage(frame, pred, w):
    positive = np.isin(pred, POS)
    masks = {
        "sensitivity": frame.label.isin(POS),
        "cancer": frame.original_label.isin(["BCC", "SCC", "MEL"]),
        "ak": frame.original_label == "ACK",
        "specificity": ~frame.label.isin(POS),
    }
    result = {}
    for name, mask in masks.items():
        hit = ~positive if name == "specificity" else positive
        result[name] = {
            **ci(rate(w, mask.to_numpy(), hit)),
            "n_images": mask.sum(),
            "n_patients": frame.group[mask].nunique(),
            "hits": (mask & hit).sum(),
        }
    return result


def _lac(cal, pc, test, pt, alpha):
    q = conformal_quantile(true_label_scores(pc, cal.label.to_numpy(), "lac"), alpha)
    sets = prediction_sets(pt, q, "lac")
    y = test.label.to_numpy()
    benign = ~np.isin(y, POS)
    return dict(
        coverage=sets[np.arange(len(y)), y].mean(),
        set_size=sets.sum(axis=1).mean(),
        benign_no_positive=(~sets[benign][:, POS].any(axis=1)).mean(),
        ba=balanced_accuracy_score(y, pt.argmax(axis=1)),
    )


def _budget(run, features, cal, test):
    cfg = run.config
    params = cfg["budget"]
    both = pd.concat([cal, test])
    source = read_aligned(run.args.inputs, "chosen/siglip2_base/shift.csv", both)
    pc, pt = proba(source.loc[cal.index]), proba(source.loc[test.index])
    result = {"source_full": _lac(cal, pc, test, pt, cfg["alpha"])}
    records = []
    for frac in cfg["fractions"]:
        splits = GroupShuffleSplit(n_splits=cfg["repeats"], train_size=frac, random_state=run.seed)
        for i, (fit, hold) in enumerate(splits.split(cal, groups=cal.group)):
            train, remain = cal.iloc[fit], cal.iloc[hold]
            x, z = matrices(features, train, pd.concat([remain, test]), params["pca_dim"], run.seed)
            lr = fit_lr(cfg, params["C"], x, train)
            # Preserve the five-column label order even when a split lacks MEL.
            probs = np.zeros((len(z), len(CLASSES)))
            probs[:, lr.classes_] = lr.predict_proba(z)
            for name, a, b in [
                ("source", pc[hold], pt),
                ("target", probs[: len(hold)], probs[len(hold) :]),
            ]:
                records.append(
                    dict(
                        fraction=frac,
                        repeat=i,
                        model=name,
                        n_train=len(fit),
                        n_calib=len(hold),
                        **_lac(remain, a, test, b, cfg["alpha"]),
                    )
                )
        run.log.info("Budget %.2f complete", frac)
    df = pd.DataFrame(records)
    df.to_csv(run.output_dir / "budget.csv", index=False)
    for (frac, name), rows in df.groupby(["fraction", "model"]):
        result[f"{frac}/{name}"] = {
            k: dict(mean=v.mean(), p025=v.quantile(0.025), p975=v.quantile(0.975))
            for k, v in rows.drop(columns=["fraction", "repeat", "model"]).items()
        }
    return result


def main() -> None:
    args = base_parser(__doc__).parse_args()
    run = start_run(args)
    cfg = run.config
    frame = load_splits(args.inputs)
    ham = frame[frame.domain == "ham10000"]
    pad = frame[frame.domain == "pad_ufes20"]
    ht = ham[ham.split == "train"]
    best = select_lr(run, frame, ht, ham[ham.split == "val"])
    metrics = {"selection": best}
    if args.evaluate_test:
        test = pad[pad.split == "test"]
        htest = ham[ham.split == "test"]
        cal = pad[pad.split == "calib"]
        wp = weights(test, cfg, run.seed)
        wh = weights(htest, cfg, np.random.SeedSequence(run.seed).spawn(1)[0])
        h3 = {}
        keys = ("target", "source", "drop")
        for family in cfg["families"]:
            scores = {}
            for setting in ("baseline", "shift"):
                scores[setting] = {
                    b: ba(
                        wp,
                        test,
                        read_aligned(
                            args.inputs, f"{b}/{setting}/{family}/predictions.csv", test
                        ).y_pred.to_numpy(),
                    )
                    for b in cfg["backbones"]
                }
            h3[family] = contrast(scores["baseline"], scores["shift"], keys)

        fixed = {"baseline": {}, "shift": {}}
        ham_fixed = {}
        triage = {}
        ham_ba, pad_ba = {}, {}
        predictions = []
        for b in cfg["backbones"]:
            run.log.info("Fixed head and selected predictions: %s", b)
            features = load_inputs(args.inputs, frame, b)
            triage[b] = {}
            for setting, train in [("shift", ht), ("baseline", pad[pad.split == "train"])]:
                evaluation = pd.concat([test, htest]) if setting == "shift" else test
                x, z = matrices(features, train, evaluation, best["pca_dim"], run.seed)
                lr = fit_lr(cfg, best["C"], x, train)
                pred = lr.predict(z)
                fixed[setting][b] = ba(wp, test, pred[: len(test)])
                if setting == "shift":
                    ham_fixed[b] = ba(wh, htest, pred[len(test) :])
                rows = pd.DataFrame(
                    lr.predict_proba(z), columns=PROBA_COLUMNS, index=evaluation.index
                )
                predictions.append(
                    rows.assign(
                        backbone=b,
                        setting=setting,
                        domain=evaluation.domain,
                        y_true=evaluation.label,
                        y_pred=pred,
                    )
                )
            for variant in ("shift", "shift_prior", "baseline"):
                path = f"chosen/{b}/{variant}.csv"
                pred = read_aligned(args.inputs, path, test).y_pred.to_numpy()
                triage[b][variant] = _triage(test, pred, wp)
                if variant == "shift":
                    ham_ba[b] = ba(
                        wh, htest, read_aligned(args.inputs, path, htest).y_pred.to_numpy()
                    )
                    pad_ba[b] = ba(wp, test, pred)
        pd.concat(predictions).to_csv(run.output_dir / "predictions.csv")
        h3["fixed_lr"] = contrast(fixed["baseline"], fixed["shift"], keys)
        metrics.update(h3=h3, gap=contrast(ham_ba, pad_ba, ("ham", "pad", "gap")), triage=triage)
        metrics["gap_fixed_lr"] = contrast(ham_fixed, fixed["shift"], ("ham", "pad", "gap"))
        metrics["budget"] = _budget(run, load_inputs(args.inputs, frame, "siglip2_base"), cal, test)
    write_json(run.output_dir / "metrics.json", metrics)
    finish_run(run)


if __name__ == "__main__":
    main()
