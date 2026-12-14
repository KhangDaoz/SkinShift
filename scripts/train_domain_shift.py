"""S2 (E1): per backbone, a shift model trained on HAM10000 and a baseline on PAD-UFES-20."""

import os

from skinshift.data.loading import load_features, load_splits
from skinshift.models.experiment import run_setting
from skinshift.models.search import Setting
from skinshift.runtime import base_parser, finish_run, start_run, write_json

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--backbones", nargs="*", default=None)
    parser.add_argument("--classifiers", nargs="*", default=None)
    parser.add_argument("--n-jobs", type=int, default=None, help="Override n_jobs of the config.")
    parser.add_argument("--resume", action="store_true", help="Skip classifiers with best.json.")
    args = parser.parse_args()
    run = start_run(args)
    cfg = dict(run.config)
    if args.n_jobs:
        cfg["n_jobs"] = args.n_jobs
    frame = load_splits(args.inputs)
    fields = cfg["clinical_fields"]
    settings = [
        Setting("shift", "ham10000", True, fields),
        Setting("baseline", "pad_ufes20", True, fields),
    ]
    summary = {}
    for backbone in args.backbones or cfg["backbones"]:
        image = load_features(args.inputs, backbone, frame.index)
        for setting in settings:
            run.log.info("%s / %s", backbone, setting.name)
            results = run_setting(
                frame,
                image,
                setting,
                args.classifiers or cfg["classifiers"],
                cfg,
                run.output_dir / backbone / setting.name,
                args.device,
                run.seed,
                args.evaluate_test,
                args.resume,
                run.log,
            )
            summary[f"{backbone}/{setting.name}"] = {
                name: {"selection_score": r["score"], "pca_dim": r["pca_dim"]}
                for name, r in results.items()
            }
    write_json(run.output_dir / "metrics.json", {"selection": summary})
    finish_run(run)


if __name__ == "__main__":
    main()
