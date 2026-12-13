"""Sensitivity analyses of E1 predictions and calibration budgets."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit

from skinshift.data.common import CLASS_INDEX, CLASSES
from skinshift.data.loading import load_features, load_splits
from skinshift.evaluation.conformal import conformal_quantile, prediction_sets, true_label_scores
from skinshift.evaluation.metrics import group_bootstrap_weights
from skinshift.evaluation.results import PROBA_COLUMNS, load_predictions, proba
from skinshift.models.search import feature_pipeline, model_inputs
from skinshift.runtime import base_parser, find_input, finish_run, start_run, write_json

POS = [CLASS_INDEX[k] for k in ("AK/SCC", "BCC", "MEL")]


def _read(inputs, path, frame):
    rows = load_predictions(find_input(inputs, path)).set_index("id")
    if not rows.index.is_unique:
        raise ValueError(f"Duplicate IDs in {path}")
    rows = rows.loc[frame.index]
    if not (rows.y_true.equals(frame.label) and rows.group.equals(frame.group)):
        raise ValueError(f"Misaligned labels or groups in {path}")
    return rows


def _weights(frame, cfg, seed):
    return np.vstack(
        [
            np.ones(len(frame)),
            *group_bootstrap_weights(frame.group.to_numpy(), cfg["n_bootstrap"], seed),
        ]
    )


def _rate(weights, mask, hit):
    denom = weights @ mask.astype(float)
    return np.divide(
        weights @ (mask & hit).astype(float),
        denom,
        out=np.full(len(weights), np.nan),
        where=denom > 0,
    )


def _ba(weights, frame, pred):
    y = frame.label.to_numpy()
    return np.nanmean([_rate(weights, y == i, y == pred) for i in range(len(CLASSES))], axis=0)


def _ci(values):
    draws = values[1:]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return dict(value=values[0], ci_low=lo, ci_high=hi, n_boot=np.isfinite(draws).sum())


def _contrast(first, second, key):
    delta = {b: first[b] - second[b] for b in first}
    return {
        "backbones": {
            b: {key[0]: _ci(first[b]), key[1]: _ci(second[b]), key[2]: _ci(delta[b])} for b in first
        },
        "pairs": {f"{a} - {b}": _ci(delta[a] - delta[b]) for a, b in combinations(first, 2)},
    }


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
            **_ci(_rate(w, mask.to_numpy(), hit)),
            "n_images": mask.sum(),
            "n_patients": frame.group[mask].nunique(),
            "hits": (mask & hit).sum(),
        }
    return result


def _features(inputs, frame, b):
    image = load_features(inputs, b, frame.index)
    return model_inputs(frame, image), image.shape[1]


def _matrices(features, train, evaluation, dim, seed):
    x, width = features
    pipe = feature_pipeline(dim, width, "common", seed)
    return (
        pipe.fit_transform(x.loc[train.index]).astype(np.float32),
        pipe.transform(x.loc[evaluation.index]).astype(np.float32),
    )


def _fit(cfg, c, x, train):
    return LogisticRegression(
        C=c, class_weight="balanced", max_iter=cfg["max_iter"], random_state=cfg["seed"]
    ).fit(x, train.label)


def _select(run, frame, train, val):
    cfg = run.config
    scores = []
    for b in cfg["backbones"]:
        features = _features(run.args.inputs, frame, b)
        for dim in cfg["pca_dims"]:
            x, z = _matrices(features, train, val, dim, run.seed)
            for c in cfg["C"]:
                pred = _fit(cfg, c, x, train).predict(z)
                scores.append(
                    dict(backbone=b, pca_dim=dim, C=c, ba=balanced_accuracy_score(val.label, pred))
                )
    means = pd.DataFrame(scores).groupby(["pca_dim", "C"]).ba.mean()
    dim, c = means.idxmax()
    run.log.info("HAM validation selection PCA=%s C=%s mean BA=%.5f", dim, c, means.max())
    return dict(pca_dim=dim, C=c, mean_ba=means.max(), scores=scores)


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
    source = _read(run.args.inputs, "chosen/siglip2_base/shift.csv", both)
    pc, pt = proba(source.loc[cal.index]), proba(source.loc[test.index])
    result = {"source_full": _lac(cal, pc, test, pt, cfg["alpha"])}
    records = []
    for frac in cfg["fractions"]:
        splits = GroupShuffleSplit(n_splits=cfg["repeats"], train_size=frac, random_state=run.seed)
        for i, (fit, hold) in enumerate(splits.split(cal, groups=cal.group)):
            train, remain = cal.iloc[fit], cal.iloc[hold]
            x, z = _matrices(
                features, train, pd.concat([remain, test]), params["pca_dim"], run.seed
            )
            lr = _fit(cfg, params["C"], x, train)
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
    best = _select(run, frame, ht, ham[ham.split == "val"])
    metrics = {"selection": best}
    if args.evaluate_test:
        test = pad[pad.split == "test"]
        htest = ham[ham.split == "test"]
        cal = pad[pad.split == "calib"]
        wp = _weights(test, cfg, run.seed)
        wh = _weights(htest, cfg, np.random.SeedSequence(run.seed).spawn(1)[0])
        h3 = {}
        keys = ("target", "source", "drop")
        for family in cfg["families"]:
            scores = {}
            for setting in ("baseline", "shift"):
                scores[setting] = {
                    b: _ba(
                        wp,
                        test,
                        _read(
                            args.inputs, f"{b}/{setting}/{family}/predictions.csv", test
                        ).y_pred.to_numpy(),
                    )
                    for b in cfg["backbones"]
                }
            h3[family] = _contrast(scores["baseline"], scores["shift"], keys)

        fixed = {"baseline": {}, "shift": {}}
        ham_fixed = {}
        triage = {}
        ham_ba, pad_ba = {}, {}
        predictions = []
        for b in cfg["backbones"]:
            run.log.info("Fixed head and selected predictions: %s", b)
            features = _features(args.inputs, frame, b)
            triage[b] = {}
            for setting, train in [("shift", ht), ("baseline", pad[pad.split == "train"])]:
                evaluation = pd.concat([test, htest]) if setting == "shift" else test
                x, z = _matrices(features, train, evaluation, best["pca_dim"], run.seed)
                lr = _fit(cfg, best["C"], x, train)
                pred = lr.predict(z)
                fixed[setting][b] = _ba(wp, test, pred[: len(test)])
                if setting == "shift":
                    ham_fixed[b] = _ba(wh, htest, pred[len(test) :])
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
                pred = _read(args.inputs, path, test).y_pred.to_numpy()
                triage[b][variant] = _triage(test, pred, wp)
                if variant == "shift":
                    ham_ba[b] = _ba(wh, htest, _read(args.inputs, path, htest).y_pred.to_numpy())
                    pad_ba[b] = _ba(wp, test, pred)
        pd.concat(predictions).to_csv(run.output_dir / "predictions.csv")
        h3["fixed_lr"] = _contrast(fixed["baseline"], fixed["shift"], keys)
        metrics.update(h3=h3, gap=_contrast(ham_ba, pad_ba, ("ham", "pad", "gap")), triage=triage)
        metrics["gap_fixed_lr"] = _contrast(ham_fixed, fixed["shift"], ("ham", "pad", "gap"))
        metrics["budget"] = _budget(run, _features(args.inputs, frame, "siglip2_base"), cal, test)
    write_json(run.output_dir / "metrics.json", metrics)
    finish_run(run)


if __name__ == "__main__":
    main()
