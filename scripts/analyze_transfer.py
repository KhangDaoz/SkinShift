"""Calibration, subgroup errors, image-only transfer and CORAL on frozen features."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from skinshift.data.common import CLASS_INDEX, CLASSES
from skinshift.data.loading import load_splits
from skinshift.evaluation.conformal import (
    conformal_quantile,
    mondrian_quantiles,
    prediction_sets,
    true_label_scores,
)
from skinshift.evaluation.plots import SERIES, plt, save
from skinshift.evaluation.results import choose, load_best, model_dirs, proba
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
from skinshift.models.classifiers import fit_classifier, make_classifier, predict_proba5
from skinshift.runtime import (
    base_parser,
    finish_run,
    read_json,
    seed_everything,
    start_run,
    write_json,
)

MEL = CLASS_INDEX["MEL"]
AK = CLASS_INDEX["AK/SCC"]


def _subset(groups, size, rng):
    """Closest prefix of shuffled whole patients, without using their labels."""
    unique, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = rng.permutation(len(unique))
    k = np.abs(counts[order].cumsum() - size).argmin() + 1
    return np.flatnonzero(np.isin(inv, order[:k]))


def _summary(values, draws):
    return dict(
        mean=np.mean(values),
        p025=np.percentile(values, 2.5),
        p975=np.percentile(values, 97.5),
        ci_low=np.nanpercentile(draws[1:], 2.5),
        ci_high=np.nanpercentile(draws[1:], 97.5),
        n_boot=np.isfinite(draws[1:]).sum(),
    )


def _calibration(run, ham, pad, cal, wh, wp):
    cfg = run.config
    alpha = cfg["alpha"]
    path = "chosen/siglip2_base/shift.csv"
    ph, pp, pc = [proba(read_aligned(run.args.inputs, path, d)) for d in (ham, pad, cal)]
    records = []

    def evaluate(task, method, domain, size, frame, w, iterations):
        # Normalize each split equally. Bootstrap the held-out clusters, conditional
        # on the fitted thresholds. Split percentiles quantify calibration variability.
        totals = {}
        rows = []
        y = frame.label.to_numpy()
        for i, (idx, sets, n, inf) in enumerate(iterations):
            row = dict(
                task=task,
                method=method,
                domain=domain,
                size=size,
                repeat=i,
                n_cal=n,
                n_eval=len(idx),
                mel_infinite=inf,
            )
            hit = sets[np.arange(len(idx)), y[idx]].astype(float)
            stats = {"coverage": (idx, hit), "set_size": (idx, sets.sum(1))}
            if task == "curve":
                m = y[idx] == AK
                stats["coverage_AK/SCC"] = (idx[m], hit[m])
            for key, (ix, v) in stats.items():
                row[key] = v.mean()
                num, den = totals.setdefault(key, np.zeros((2, len(y))))
                num[ix] += v / len(ix)
                den[ix] += 1 / len(ix)
            rows.append(row)
        records.extend(rows)
        result = {"repeats": len(rows), "mean_n_cal": np.mean([r["n_cal"] for r in rows])}
        if method == "mondrian":
            result["mel_infinite"] = sum(r["mel_infinite"] for r in rows)
        for key, (num, den) in totals.items():
            result[key] = _summary([r[key] for r in rows], (w @ num) / (w @ den))
        return result

    clean = {}
    splits = list(
        GroupShuffleSplit(n_splits=cfg["repeats"], train_size=0.5, random_state=run.seed).split(
            ham, groups=ham.group
        )
    )
    for method in ("lac", "aps"):
        scores = true_label_scores(ph, ham.label.to_numpy(), method)
        hs, ps = [], []
        for train, test in splits:
            q = conformal_quantile(scores[train], alpha)
            hs.append((test, prediction_sets(ph[test], q, method), len(train), False))
            ps.append((np.arange(len(pad)), prediction_sets(pp, q, method), len(train), False))
        clean[method] = {
            "ham": evaluate("clean", method, "ham", "half", ham, wh, hs),
            "pad": evaluate("clean", method, "pad", "half", pad, wp, ps),
        }
    curve = {}
    rng = np.random.default_rng(run.seed)
    scores = true_label_scores(pc, cal.label.to_numpy(), "lac")
    for size in cfg["sizes"]:
        curve[size] = {}
        runs = {"marginal": [], "mondrian": []}
        for _ in range(1 if size == len(cal) else cfg["repeats"]):
            ix = _subset(cal.group, size, rng)
            marginal = conformal_quantile(scores[ix], alpha)
            q = mondrian_quantiles(scores[ix], cal.label.to_numpy()[ix], alpha, len(CLASSES))
            for name, threshold in [("marginal", marginal), ("mondrian", q)]:
                runs[name].append(
                    (
                        np.arange(len(pad)),
                        prediction_sets(pp, threshold, "lac"),
                        len(ix),
                        bool(name == "mondrian" and np.isinf(q[MEL])),
                    )
                )
        for name, items in runs.items():
            curve[size][name] = evaluate("curve", name, "pad", size, pad, wp, items)
    pd.DataFrame(records).to_csv(run.output_dir / "calibration.csv", index=False)
    return clean, curve


def _plot(run, curve):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    sizes = list(curve)
    for i, name in enumerate(("marginal", "mondrian")):
        rows = [curve[n][name]["coverage"] for n in sizes]
        ax.plot(
            sizes,
            [r["mean"] for r in rows],
            marker="os"[i],
            color=SERIES[i],
            label=name.title() + " LAC",
        )
        ax.fill_between(
            sizes,
            [r["ci_low"] for r in rows],
            [r["ci_high"] for r in rows],
            color=SERIES[i],
            alpha=0.13,
        )
    ax.axhline(1 - run.config["alpha"], ls="--", color="#444444", lw=1, label="Target")
    ax.set(
        xticks=sizes,
        xlabel="Requested calibration images (whole patients)",
        ylabel="PAD test coverage",
        title="SigLIP 2 / TabPFN   ·   95% patient bootstrap intervals",
    )
    ax.legend(ncol=3, loc="lower right")
    save(fig, run.output_dir / "figures" / "calibration_size.png")


def _coral(source, target, ridge):
    """Match image means and regularized covariances in the shared PCA basis."""

    def power(x, p):
        values, vectors = np.linalg.eigh(np.cov(x, rowvar=False))
        return (vectors * (values.clip(min=0) + ridge) ** p) @ vectors.T

    return (
        (source - source.mean(0)) @ power(source, -0.5) @ power(target, 0.5) + target.mean(0)
    ).astype(source.dtype)


def _recalls(test, w, pred):
    y = test.label.to_numpy()
    return {name: ci(rate(w, y == i, pred == i)) for i, name in enumerate(CLASSES)}


def _errors(test, w, pred):
    result = {}
    for group in ("ACK", "SCC"):
        mask = test.original_label.to_numpy() == group
        counts = {name: int(np.sum(mask & (pred == i))) for i, name in enumerate(CLASSES)}
        result[group] = dict(
            n_images=mask.sum(),
            n_patients=test.group[mask].nunique(),
            recall=ci(rate(w, mask, pred == AK)),
            counts=counts,
            proportions={name: ci(rate(w, mask, pred == i)) for i, name in enumerate(CLASSES)},
        )
    return result


def _four(test, w, pred):
    y = test.label.to_numpy()
    return np.nanmean([rate(w, y == i, pred == i) for i in range(len(CLASSES)) if i != MEL], axis=0)


def _refits(run, b, data, ht, pt, test, w, predictions):
    results = {}
    scores = {}
    for setting, train in [("shift", ht), ("baseline", pt)]:
        directory = choose(model_dirs(run.args.inputs, f"{b}/{setting}"))
        best = load_best(directory)
        cfg = read_json(directory.parents[2] / "run.json")["config"]
        name = best["classifier"]
        run.log.info("%s %s refit %s", b, setting, name)
        # Full-SVD PCA, clinical encoding and scaling are deterministic.
        x, z = matrices(data, train, test, best["pca_dim_final"], run.seed)
        scores[setting] = []
        for seed in run.config["refit_seeds"]:
            seed_everything(seed)
            est = make_classifier(
                name, best["params"], cfg, run.args.device, seed, len(train), final=True
            )
            est = fit_classifier(
                name, est, x, train.label.to_numpy(), train.group.to_numpy(), cfg, seed, final=True
            )
            pred = predict_proba5(est, z).argmax(1)
            predictions.append(
                test[["id", "domain", "label"]].assign(
                    backbone=b, model=f"refit_{setting}", seed=seed, y_pred=pred
                )
            )
            scores[setting].append(ba(w, test, pred))
            del est
        results[setting + "_classifier"] = name
    scores["drop"] = np.subtract(scores["baseline"], scores["shift"])
    for key, values in scores.items():
        points = np.asarray(values)[:, 0]
        results[key] = dict(
            mean=ci(np.mean(values, axis=0)),
            sd=points.std(ddof=1) if len(points) > 1 else None,
            minimum=points.min(),
            maximum=points.max(),
            by_seed={
                seed: ci(v) for seed, v in zip(run.config["refit_seeds"], values, strict=True)
            },
        )
    return results


def _evaluate(run, frame, ht, pt, best):
    cfg = run.config
    pad = frame[frame.domain == "pad_ufes20"]
    test = pad[pad.split == "test"]
    cal = pad[pad.split == "calib"]
    htest = frame[(frame.domain == "ham10000") & (frame.split == "test")]
    wp = weights(test, cfg, run.seed)
    wh = weights(htest, cfg, np.random.SeedSequence(run.seed).spawn(1)[0])
    clean, curve = _calibration(run, htest, test, cal, wh, wp)
    _plot(run, curve)
    run.log.info("Calibration complete")
    fixed = cfg["fixed"]
    old = pd.read_csv(run.args.fixed_run / "predictions.csv")
    old = old[old.domain == "pad_ufes20"]
    scores = {k: {"baseline": {}, "shift": {}} for k in ("selected", "fixed_lr", "image")}
    ham_scores = {}
    errors, coral, predictions, refits = {}, {}, [], {}
    for b in cfg["backbones"]:
        run.log.info("Evaluating %s", b)
        errors[b] = {}
        for setting in ("shift", "baseline", "shift_prior"):
            pred = read_aligned(
                run.args.inputs, f"chosen/{b}/{setting}.csv", test
            ).y_pred.to_numpy()
            errors[b][setting] = _errors(test, wp, pred)
            if setting != "shift_prior":
                scores["selected"][setting][b] = _four(test, wp, pred)
                rows = (
                    old[(old.backbone == b) & (old.setting == setting)]
                    .set_index("id")
                    .loc[test.index]
                )
                if not rows.y_true.equals(test.label):
                    raise ValueError("Fixed LR predictions do not match PAD labels")
                scores["fixed_lr"][setting][b] = _four(test, wp, rows.y_pred.to_numpy())
        data = load_inputs(run.args.inputs, frame, b)

        def record(rows, model, pred, b=b):
            predictions.append(
                rows[["id", "domain", "label"]].assign(
                    backbone=b, model=model, seed=run.seed, y_pred=pred
                )
            )

        for setting, train in [("shift", ht), ("baseline", pt)]:
            ev = pd.concat([test, htest]) if setting == "shift" else test
            x, z = matrices(data, train, ev, best["pca_dim"], run.seed, fields=None)
            pred = fit_lr(cfg, best["C"], x, train).predict(z)
            record(ev, "image_" + setting, pred)
            scores["image"][setting][b] = ba(wp, test, pred[: len(test)])
            if setting == "shift":
                ham_scores[b] = ba(wh, htest, pred[len(test) :])

        # The control and CORAL use exactly the same PAD test matrix.
        dim = fixed["pca_dim"]
        x, z = matrices(data, ht, pd.concat([test, pt]), dim, run.seed)
        aligned = x.copy()
        aligned[:, :dim] = _coral(x[:, :dim], z[len(test) :, :dim], cfg["ridge"])
        original = fit_lr(cfg, fixed["C"], x, ht).predict(z[: len(test)])
        adapted = fit_lr(cfg, fixed["C"], aligned, ht).predict(z[: len(test)])
        expected = (
            old[(old.backbone == b) & (old.setting == "shift")].set_index("id").loc[test.index]
        )
        if not np.array_equal(original, expected.y_pred):
            raise ValueError("Unaligned control differs from v6")
        record(test, "control", original)
        record(test, "coral", adapted)
        base = ba(wp, test, original)
        after = ba(wp, test, adapted)
        coral[b] = dict(
            control=ci(base),
            coral=ci(after),
            gain=ci(after - base),
            recall_control=_recalls(test, wp, original),
            recall_coral=_recalls(test, wp, adapted),
        )
        if run.args.refit:
            refits[b] = _refits(run, b, data, ht, pt, test, wp, predictions)
    pd.concat(predictions).to_csv(run.output_dir / "predictions.csv", index=False)
    drops = {
        k: contrast(v["baseline"], v["shift"], ("target", "source", "drop"))
        for k, v in scores.items()
    }
    image = dict(
        drop=drops.pop("image"),
        gap=contrast(ham_scores, scores["image"]["shift"], ("ham", "pad", "gap")),
    )
    return dict(
        clean_ham=clean,
        calibration_curve=curve,
        without_mel=drops,
        ack_scc=errors,
        image_only=image,
        coral=coral,
        refits=refits,
    )


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = base_parser(__doc__)
    parser.add_argument(
        "--fixed-run", type=Path, required=True, help="Analysis run from results-v6"
    )
    parser.add_argument(
        "--refit", action="store_true", help="Refit selected E1 classifiers across seeds"
    )
    args = parser.parse_args()
    run = start_run(
        args,
        input_files=[args.fixed_run / k for k in ("predictions.csv", "metrics.json", "run.json")],
    )
    previous = read_json(args.fixed_run / "metrics.json")["selection"]
    if any(previous[k] != v for k, v in run.config["fixed"].items()):
        raise ValueError("Fixed LR must match the previous selection")
    frame = load_splits(args.inputs)
    ham = frame[frame.domain == "ham10000"]
    ht = ham[ham.split == "train"]
    pt = frame[(frame.domain == "pad_ufes20") & (frame.split == "train")]
    best = select_lr(run, frame, ht, ham[ham.split == "val"], fields=None)
    result = dict(image_selection=best, fixed=run.config["fixed"])
    if args.evaluate_test:
        result.update(_evaluate(run, frame, ht, pt, best))
    write_json(run.output_dir / "metrics.json", result)
    finish_run(run)


if __name__ == "__main__":
    main()
