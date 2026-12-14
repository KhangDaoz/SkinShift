"""S4 (E2): image only, clinical only, and both, across domains and within PAD-UFES-20."""

import os

from skinshift.data.loading import load_features, load_splits
from skinshift.models.experiment import run_setting
from skinshift.models.search import Setting
from skinshift.runtime import base_parser, find_input, finish_run, read_json, start_run, write_json

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--classifiers", nargs="*", default=None)
    parser.add_argument("--settings", nargs="*", default=None)
    parser.add_argument("--n-jobs", type=int, default=None, help="Override n_jobs of the config.")
    parser.add_argument("--resume", action="store_true", help="Skip classifiers with best.json.")
    args = parser.parse_args()
    run = start_run(args)
    cfg = dict(run.config)
    if args.n_jobs:
        cfg["n_jobs"] = args.n_jobs
    backbone = read_json(find_input(args.inputs, "main_backbone.json"))["backbone"]
    run.log.info("Main backbone: %s", backbone)
    frame = load_splits(args.inputs)
    image = load_features(args.inputs, backbone, frame.index)
    summary = {"backbone": backbone, "selection": {}}
    for name in args.settings or list(cfg["settings"]):
        spec = cfg["settings"][name]
        setting = Setting(name, spec["train_domain"], spec["use_image"], spec["fields"])
        prefix = backbone if setting.use_image else "clinical"
        run.log.info("%s / %s", prefix, name)
        results = run_setting(
            frame,
            image if setting.use_image else None,
            setting,
            args.classifiers or cfg["classifiers"],
            cfg,
            run.output_dir / prefix / name,
            args.device,
            run.seed,
            args.evaluate_test,
            args.resume,
            run.log,
        )
        summary["selection"][f"{prefix}/{name}"] = {
            clf: {"selection_score": r["score"], "pca_dim": r["pca_dim"]}
            for clf, r in results.items()
        }
    write_json(run.output_dir / "metrics.json", summary)
    finish_run(run)


if __name__ == "__main__":
    main()
