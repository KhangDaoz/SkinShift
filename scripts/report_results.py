"""Summarise E1, E2 and E3 outputs into Markdown tables for H1-H4 (results.md).

Reads the metrics.json files of collect_domain_shift, collect_clinical and evaluate_conformal
found below --inputs. Writes results.md and copies every figure into figures/.
"""

import json
import shutil

from skinshift.data.common import CLASSES
from skinshift.runtime import base_parser, find_input, find_inputs, load_config, start_run


def ci(v: dict, pct: bool = True) -> str:
    f = 100 if pct else 1
    return f"{v['value'] * f:.1f} [{v['ci_low'] * f:.1f}, {v['ci_high'] * f:.1f}]"


def main() -> None:
    args = base_parser(__doc__).parse_args()
    config = load_config(args.config, args.smoke)
    e1_path = find_input(args.inputs, "collect_domain_shift/metrics.json")
    e2_path = find_input(args.inputs, "collect_clinical/metrics.json")
    e3_path = find_input(args.inputs, "evaluate_conformal/metrics.json")
    log = start_run(args, config, inputs=[e1_path, e2_path, e3_path])
    e1, e2, e3 = (json.loads(p.read_text()) for p in (e1_path, e2_path, e3_path))
    lines = ["# Kết quả", "", "Giá trị: điểm % [khoảng tin cậy 95%, bootstrap theo nhóm].", ""]

    models = e1["pad_test"]["models"]
    contrasts = e1["pad_test"]["contrasts"]
    backbones = sorted({k.split("/")[0] for k in models})
    lines += [
        "## H1, H3: E1 trên test PAD-UFES-20 (balanced accuracy)",
        "",
        "| Backbone | Học trên HAM10000 | Học trên PAD-UFES-20 | Suy giảm | "
        "Suy giảm sau prior shift adjustment | Test HAM10000 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for b in backbones:
        lines.append(
            f"| {b} | {ci(models[f'{b}/shift']['balanced_accuracy'])} "
            f"| {ci(models[f'{b}/baseline']['balanced_accuracy'])} "
            f"| {ci(contrasts[f'drop/{b}']['balanced_accuracy'])} "
            f"| {ci(contrasts[f'drop_prior_adjusted/{b}']['balanced_accuracy'])} "
            f"| {ci(e1['ham_test'][b]['balanced_accuracy'])} |"
        )
    lines += [
        "",
        f"Backbone chính: {e1['main_backbone']['backbone']} ({e1['main_backbone']['classifier']}).",
        "",
    ]
    lines += ["Suy giảm recall theo lớp (học trên PAD-UFES-20 trừ học trên HAM10000):", ""]
    lines += ["| Backbone | " + " | ".join(CLASSES) + " |", "| --- |" + " --- |" * len(CLASSES)]
    for b in backbones:
        cells = [ci(contrasts[f"drop/{b}"][f"recall/{c}"]) for c in CLASSES]
        lines.append(f"| {b} | " + " | ".join(cells) + " |")
    pairs = [k for k in contrasts if " - drop/" in k]
    lines += [
        "",
        "Khác biệt mức suy giảm giữa các cặp backbone (H3):",
        "",
        "| Cặp | Hiệu suy giảm |",
        "| --- | --- |",
    ]
    lines += [f"| {k} | {ci(contrasts[k]['balanced_accuracy'])} |" for k in pairs]

    lines += [
        "",
        "## H2: E2 trên test PAD-UFES-20 (balanced accuracy)",
        "",
        "| Bối cảnh, đầu vào | Bộ phân loại | Tất cả | Ảnh nét | Ảnh mờ |",
        "| --- | --- | --- | --- | --- |",
    ]
    for job, name in e2["chosen"].items():
        cells = [
            ci(e2["subsets"][s]["models"][job]["balanced_accuracy"])
            for s in ("all", "sharp", "blurry")
        ]
        lines.append(f"| {job} | {name} | " + " | ".join(cells) + " |")
    lines += ["", "| Hiệu | Tất cả | Ảnh nét | Ảnh mờ |", "| --- | --- | --- | --- |"]
    for key in e2["subsets"]["all"]["contrasts"]:
        cells = [
            ci(e2["subsets"][s]["contrasts"][key]["balanced_accuracy"])
            for s in ("all", "sharp", "blurry")
        ]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    for key, v in e2.items():
        if "gain blurry - gain sharp" in key:
            lines.append(f"\n{key}: {ci(v)}")

    lines += [
        "",
        f"## H4: E3, alpha = {e3['alpha']} ({e3['backbone']}, {e3['classifier']})",
        "",
        "| Hàm điểm, kịch bản | Coverage | Kích thước tập TB | Coverage MEL |",
        "| --- | --- | --- | --- |",
    ]
    for key, v in e3.items():
        if isinstance(v, dict) and "coverage" in v:
            lo, hi = v["coverage_ci"]
            slo, shi = v["avg_set_size_ci"]
            lines.append(
                f"| {key} | {v['coverage'] * 100:.1f} [{lo * 100:.1f}, {hi * 100:.1f}] "
                f"| {v['avg_set_size']:.2f} [{slo:.2f}, {shi:.2f}] "
                f"| {v['coverage/MEL'] * 100:.1f} |"
            )
    out = args.output_dir
    (out / "results.md").write_text("\n".join(lines) + "\n")
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    for path in find_inputs(args.inputs, "figures/*.png"):
        shutil.copy(path, figs / path.name)
    log.info("Wrote %s. Done", out / "results.md")


if __name__ == "__main__":
    main()
