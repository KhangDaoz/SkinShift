"""E2: compare image-only, clinical-only and image + clinical inputs with the main backbone.

Settings: `shift` trains on HAM10000 with the common fields; `in_domain` trains on
PAD-UFES-20 train with the PAD-specific fields too. The main backbone is read from the E1
collect output (main_backbone.json) unless --backbone is given.
"""

import json

from skinshift.data.loading import load_splits, split_files
from skinshift.features.backbones import PYTORCH_BACKBONES
from skinshift.models import classifiers as clf
from skinshift.models.experiment import Job, gather_files, load_features, run_job, write_files
from skinshift.models.search import INPUTS, FitContext, Task
from skinshift.runtime import (
    base_parser,
    find_input,
    find_inputs,
    load_config,
    process_group,
    resolve_runtime,
    shard,
    start_run,
)


def main() -> None:
    parser = base_parser(__doc__, evaluate_test=True)
    parser.add_argument("--settings", nargs="+", default=["shift", "in_domain"])
    parser.add_argument("--classifiers", nargs="+", required=True, choices=clf.CLASSIFIERS)
    parser.add_argument("--backbone", choices=PYTORCH_BACKBONES)
    args = parser.parse_args()
    config = load_config(args.config, args.smoke)
    runtime = resolve_runtime(args.device)
    with process_group(runtime):
        backbone = args.backbone
        extra = []
        if backbone is None:
            choice = find_input(args.inputs, "main_backbone.json")
            backbone = json.loads(choice.read_text())["backbone"]
            extra.append(choice)
        feature_file = find_input(args.inputs, f"features/{backbone}.npz")
        log = start_run(
            args, config, runtime, inputs=split_files(args.inputs) + [feature_file, *extra]
        )
        log.info("Main backbone: %s", backbone)
        frames = load_splits(args.inputs)
        features, _ = load_features(args.inputs, backbone, frames)
        device = f"cuda:{runtime.local_rank}" if runtime.device.type == "cuda" else "cpu"
        tabpfn = find_inputs(args.inputs, "tabpfn-v2.5-classifier*.ckpt")
        ctx = FitContext(
            device=device, seed=int(config["seed"]), tabpfn_path=tabpfn[0] if tabpfn else None
        )
        # Alternate the order per input kind so that, with two processes, the large HAM10000
        # (shift) jobs are spread over both.
        jobs = [
            Job(backbone, f"{setting}-{inputs}", Task(**config["settings"][setting], inputs=inputs))
            for i, inputs in enumerate(INPUTS)
            for setting in (args.settings if i % 2 == 0 else args.settings[::-1])
        ]
        files: dict = {}
        for job in shard(jobs, runtime):
            feats = None if job.task.inputs == "clinical" else features
            files.update(
                run_job(job, frames, feats, args.classifiers, config, ctx, args.evaluate_test)
            )
        files = gather_files(files, runtime)
        if runtime.is_main:
            write_files(args.output_dir, files)
            log.info("Wrote %d files. Done", len(files))


if __name__ == "__main__":
    main()
