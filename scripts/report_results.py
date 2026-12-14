"""S8: tables for H1-H4 in results.md and all figures in one folder, from earlier metrics.json."""

import re
import shutil

from skinshift.data.common import CLASSES
from skinshift.runtime import (
    base_parser,
    find_input,
    find_inputs,
    finish_run,
    read_json,
    start_run,
    write_json,
)


def ci(entry: dict | None, digits: int = 3) -> str:
    if entry is None or entry.get("value") is None:
        return "–"
    return (
        f"{entry['value']:.{digits}f} [{entry['ci_low']:.{digits}f}, {entry['ci_high']:.{digits}f}]"
    )


LATEX: dict[str, str] = {}
LATEX_ESCAPES = {"_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "±": r"$\pm$"}
# Display names for identifiers in the report tables; results.md keeps the raw identifiers.
DISPLAY = {
    "dinov3_convnext_tiny": "DINOv3 ConvNeXt-T",
    "dinov3_vitb16": "DINOv3 ViT-B/16",
    "efficientnet_b3": "EfficientNet-B3",
    "siglip2_base": "SigLIP~2",
    "lr": "LR",
    "knn": "KNN",
    "svm": "SVM",
    "xgboost": "XGBoost",
    "tabpfn": "TabPFN",
    "shift-image": "Shift, image",
    "shift-clinical": "Shift, clinical",
    "shift-both": "Shift, both",
    "in_domain-image": "In-domain, image",
    "in_domain-clinical": "In-domain, clinical",
    "in_domain-both": "In-domain, both",
    "ham_val/ham_test": "HAM val / HAM test",
    "ham_val/pad_test": "HAM val / PAD test",
    "pad_calib/pad_test": "PAD calib / PAD test",
    "pad_calib_mondrian/pad_test": "PAD calib, Mondrian / PAD test",
    "shift": "Shift",
    "baseline": "Baseline",
    "sharpness_tertile": "Sharpness tertile",
    "fitzpatrick": "Fitzpatrick",
    "age": "Age",
    "location": "Body site",
    "biopsied": "Biopsied",
    "head_neck": "Head and neck",
    "upper_limb": "Upper limb",
    "lower_limb": "Lower limb",
    "trunk": "Trunk",
    "missing": "Missing",
    "high": "High",
    "mid": "Mid",
    "low": "Low",
    "yes": "Yes",
    "no": "No",
    "all": "All",
    "sharp": "Sharp",
    "blurry": "Blurry",
}
NEGATIVE = re.compile(r"(?<![\w.])-(?=\d)")


def display(text: str) -> str:
    """Readable label for a raw identifier, including 'a / b' and 'a - b' combinations."""
    if text in DISPLAY:
        return DISPLAY[text]
    for sep, joined in ((" - ", " − "), (" / ", " / ")):
        if sep in text:
            return joined.join(display(part) for part in text.split(sep))
    return text


def latex_cell(value, label: bool = True) -> str:
    text = display(str(value)) if label else str(value)
    for raw, escaped in LATEX_ESCAPES.items():
        text = text.replace(raw, escaped)
    return NEGATIVE.sub(r"\\ensuremath{-}", text).replace("−", r"$-$")


def table(header: list[str], rows: list[list[str]], name: str | None = None) -> list[str]:
    """Markdown table for results.md; with `name`, also a booktabs tabular for the report."""
    if name:
        spec = "@{}l" + "r" * (len(header) - 1) + "@{}"
        body = [r"\begin{tabular}{" + spec + "}", r"\toprule"]
        body.append(" & ".join(latex_cell(h, label=False) for h in header) + r" \\")
        body.append(r"\midrule")
        body += [" & ".join(latex_cell(c) for c in row) + r" \\" for row in rows]
        body += [r"\bottomrule", r"\end{tabular}"]
        LATEX[name] = "\n".join(body) + "\n"
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines + [""]


def main() -> None:
    args = base_parser(__doc__).parse_args()
    run = start_run(args)
    out = run.output_dir
    e1 = read_json(find_input(args.inputs, "main_backbone.json"))
    m1 = read_json(_metrics_with(args.inputs, "backbones"))
    m2 = read_json(_metrics_with(args.inputs, "selection", "chosen.json"))
    m3 = read_json(_metrics_with(args.inputs, "scenarios"))
    m4 = read_json(_metrics_with(args.inputs, "domain_separation"))
    backbones = sorted(m1["backbones"])
    main_bb = e1["backbone"]
    lines = [
        "# SkinShift results",
        "",
        "All values: point estimate [95% group bootstrap CI] on the PAD-UFES-20 test split unless",
        "stated otherwise. Differences are paired on the same test images.",
        "",
        f"Main backbone (chosen on HAM10000 validation): `{main_bb}` with `{e1['classifier']}`.",
        "",
        "## H1 and H3: performance drop under the device shift (E1)",
        "",
    ]
    rows = []
    for bb in backbones:
        b = m1["backbones"][bb]
        t = b["test"]
        rows.append(
            [
                bb,
                f"{b['shift_classifier']} / {b['baseline_classifier']}",
                ci(t["ham10000_shift"]["balanced_accuracy"]),
                ci(t["pad_shift"]["balanced_accuracy"]),
                ci(t["pad_shift_prior"]["balanced_accuracy"]),
                ci(t["pad_baseline"]["balanced_accuracy"]),
                ci(t["drop_baseline_minus_shift"]["balanced_accuracy"]),
                ci(t["drop_baseline_minus_shift_prior"]["balanced_accuracy"]),
            ]
        )
    lines += ["Balanced accuracy.", ""]
    lines += table(
        [
            "Backbone",
            "Classifier shift / baseline",
            "HAM10000 test (shift)",
            "PAD test (shift)",
            "PAD test (shift + prior)",
            "PAD test (baseline)",
            "Drop",
            "Drop after prior",
        ],
        rows,
        name="e1_balanced_accuracy",
    )
    rows = []
    for bb in backbones:
        t = m1["backbones"][bb]["test"]
        rows.append(
            [
                bb,
                ci(t["pad_shift"]["macro_f1"]),
                ci(t["pad_shift_prior"]["macro_f1"]),
                ci(t["pad_baseline"]["macro_f1"]),
                ci(t["drop_baseline_minus_shift"]["macro_f1"]),
                ci(t["pad_shift"]["accuracy"]),
                ci(t["pad_shift_prior"]["accuracy"]),
            ]
        )
    lines += ["Macro-F1 and accuracy.", ""]
    lines += table(
        [
            "Backbone",
            "Macro-F1 shift",
            "Macro-F1 shift + prior",
            "Macro-F1 baseline",
            "Macro-F1 drop",
            "Accuracy shift",
            "Accuracy shift + prior",
        ],
        rows,
        name="e1_macro_f1",
    )
    rows = []
    for bb in backbones:
        t = m1["backbones"][bb]["test"]
        rows.append(
            [bb]
            + [
                f"{t['pad_shift'][f'recall_{c}']['value']:.2f} / "
                f"{t['pad_baseline'][f'recall_{c}']['value']:.2f}"
                for c in CLASSES
            ]
        )
    lines += ["Per-class recall, shift / baseline (MEL: descriptive only).", ""]
    lines += table(["Backbone", *CLASSES], rows, name="e1_recall")
    rows = [
        [bb]
        + [
            ci(m1["backbones"][bb]["test"]["drop_baseline_minus_shift"][f"recall_{c}"], 2)
            for c in CLASSES
        ]
        for bb in backbones
    ]
    lines += ["Per-class recall drop (baseline - shift).", ""]
    lines += table(["Backbone", *CLASSES], rows, name="e1_recall_drop")
    if "h3_drop_differences" in m1:
        rows = [
            [pair, ci(d["drop"]), ci(d["drop_after_prior"])]
            for pair, d in m1["h3_drop_differences"].items()
        ]
        lines += ["H3: difference of the balanced-accuracy drop between backbones (A - B).", ""]
        lines += table(
            ["Pair A - B", "Drop difference", "Drop difference after prior"],
            rows,
            name="h3_drop_differences",
        )
    rows = [
        [bb, f"{d['domain_auc_mean']:.3f} ± {d['domain_auc_std']:.3f}"]
        for bb, d in m4["domain_separation"].items()
    ]
    lines += ["Domain classifier ROC AUC (5-fold group CV, HAM10000 vs PAD-UFES-20 features).", ""]
    lines += table(["Backbone", "Domain AUC"], rows, name="domain_auc")

    lines += [f"## H2: clinical information (E2, backbone `{m2.get('backbone', main_bb)}`)", ""]
    t2 = m2["test"]
    settings = [
        s
        for s in t2
        if not s.startswith("gain") and s not in ("class_counts", "per_class_recall_all")
    ]
    rows = [
        [s, m2["selection"][s]["classifier"]]
        + [ci(t2[s][sub]["balanced_accuracy"]) for sub in ("all", "sharp", "blurry")]
        for s in settings
    ]
    lines += ["Balanced accuracy by sharpness group (median of PAD-UFES-20 train).", ""]
    lines += table(
        ["Setting", "Classifier", "All", "Sharp", "Blurry"], rows, name="e2_balanced_accuracy"
    )
    gains = [s for s in t2 if s.startswith("gain")]
    rows = [
        [g.removeprefix("gain ")]
        + [
            ci(t2[g][sub]["balanced_accuracy"])
            for sub in ("all", "sharp", "blurry", "blurry - sharp")
        ]
        for g in gains
    ]
    lines += ["Gain in balanced accuracy over image only.", ""]
    lines += table(
        ["Comparison", "All", "Sharp", "Blurry", "Blurry - sharp"], rows, name="e2_gains"
    )
    rows = [[sub] + [str(n) for n in counts.values()] for sub, counts in t2["class_counts"].items()]
    lines += ["Class counts per sharpness group.", ""]
    lines += table(["Group", *CLASSES], rows, name="e2_class_counts")

    lines += [
        f"## H4: conformal coverage (E3, alpha = {m3['alpha']}, backbone `{m3['backbone']}`)",
        "",
    ]
    rows = []
    for name, sc in m3["scenarios"].items():
        for kind in ("lac", "aps"):
            if kind in sc:
                rows.append(
                    [
                        name,
                        kind.upper(),
                        sc["n_calibration"],
                        ci(sc[kind]["coverage"]),
                        ci(sc[kind]["set_size"], 2),
                    ]
                )
    lines += table(
        ["Calibration / test", "Score", "n calib", "Coverage", "Mean set size"],
        rows,
        name="e3_coverage",
    )
    rows = []
    for name, sc in m3["scenarios"].items():
        rows.append([name] + [ci(sc["lac"][f"coverage_{c}"], 2) for c in CLASSES])
    lines += ["Per-class coverage (LAC).", ""]
    lines += table(["Calibration / test", *CLASSES], rows, name="e3_class_coverage")

    lines += ["## Error analysis", ""]
    aw, ce = m4["all_models_wrong"], m4["confident_errors"]
    lines += [
        f"- Test images every chosen E1 model gets wrong ({len(aw['models'])} models): {aw['n']} "
        f"({aw['share']:.1%}); biopsied among them {aw['biopsied_share_all_wrong']}, "
        f"in the whole test split {aw['biopsied_share_test']:.1%}. By class: {aw['by_class']}.",
        f"- Shift model errors: {ce['n_wrong']}; mean confidence when wrong "
        f"{ce['mean_confidence_wrong']:.3f}, when right {ce['mean_confidence_right']:.3f}; "
        f"share of errors with confidence > 0.9: {ce['share_wrong_above_0.9']:.1%}.",
        f"- Recall of AK/SCC on ACK vs SCC images: {m4['ack_vs_scc_recall']}.",
        "",
    ]
    rows = []
    for setting in ("shift", "baseline"):
        for name, groups in m4["subgroups"][setting].items():
            for value, g in groups.items():
                rows.append([setting, name, value, g["n"], ci(g["metrics"]["balanced_accuracy"])])
    lines += ["Balanced accuracy by subgroup (small groups are descriptive only).", ""]
    lines += table(
        ["Model", "Subgroup", "Value", "n", "Balanced accuracy"], rows, name="error_subgroups"
    )
    (out / "results.md").write_text("\n".join(lines) + "\n")
    (out / "tables").mkdir()
    for name, body in LATEX.items():
        (out / "tables" / f"{name}.tex").write_text(body)

    figure_dir = out / "figures"
    figure_dir.mkdir()
    copied = []
    for figure in find_inputs(args.inputs, "figures/*.png"):
        shutil.copy(figure, figure_dir / figure.name)
        copied.append(figure.name)
    write_json(out / "metrics.json", {"figures": sorted(copied), "main_backbone": main_bb})
    finish_run(run)


def _metrics_with(inputs, key: str, sibling: str | None = None):
    """The metrics.json among --inputs that has top-level `key` (and file `sibling` next to it)."""
    for path in find_inputs(inputs, "metrics.json"):
        if key in read_json(path) and (sibling is None or (path.parent / sibling).exists()):
            return path
    raise FileNotFoundError(f"No metrics.json with {key!r} in --inputs")


if __name__ == "__main__":
    main()
