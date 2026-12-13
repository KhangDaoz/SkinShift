"""E1: for each backbone, select and refit the domain-shift model (trained on HAM10000) and the
in-domain baseline (trained on PAD-UFES-20 train), on image features plus common clinical fields.

Under torchrun, the (backbone, domain) jobs are shared between processes; the main process
writes every result.
"""

from skinshift.data.loading import load_splits, split_files
from skinshift.features.backbones import ALL_BACKBONES
from skinshift.models import classifiers as clf
from skinshift.models.experiment import Job, gather_files, load_features, run_job, write_files
from skinshift.models.search import FitContext, Task
from skinshift.runtime import (
    base_parser,
    find_inputs,
    load_config,
    process_group,
    resolve_runtime,
    shard,
    start_run,
)


def main() -> None:
    parser = base_parser(__doc__, evaluate_test=True)
    parser.add_argument("--backbones", nargs="+", required=True, choices=ALL_BACKBONES)
    parser.add_argument("--classifiers", nargs="+", required=True, choices=clf.CLASSIFIERS)
    args = parser.parse_args()
    config = load_config(args.config, args.smoke)
    runtime = resolve_runtime(args.device)
    with process_group(runtime):
        feature_files = [
            p for b in args.backbones for p in find_inputs(args.inputs, f"features/{b}.npz")
        ]
        log = start_run(args, config, runtime, inputs=split_files(args.inputs) + feature_files)
        frames = load_splits(args.inputs)
        device = f"cuda:{runtime.local_rank}" if runtime.device.type == "cuda" else "cpu"
        tabpfn = find_inputs(args.inputs, "tabpfn-v2.5-classifier*.ckpt")
        ctx = FitContext(
            device=device, seed=int(config["seed"]), tabpfn_path=tabpfn[0] if tabpfn else None
        )
        fields = config["clinical_fields"]
        # Alternate the order per backbone so that, with two processes, each one gets the same
        # number of HAM10000 (large) and PAD-UFES-20 (small) jobs.
        pairs = (("shift", "ham10000"), ("baseline", "pad_ufes20"))
        jobs = [
            Job(b, name, Task(domain, "both", fields))
            for i, b in enumerate(args.backbones)
            for name, domain in (pairs if i % 2 == 0 else pairs[::-1])
        ]
        files: dict = {}
        cache: dict = {}
        for job in shard(jobs, runtime):
            if job.backbone not in cache:
                cache = {job.backbone: load_features(args.inputs, job.backbone, frames)[0]}
            files.update(
                run_job(
                    job,
                    frames,
                    cache[job.backbone],
                    args.classifiers,
                    config,
                    ctx,
                    args.evaluate_test,
                )
            )
        files = gather_files(files, runtime)
        if runtime.is_main:
            write_files(args.output_dir, files)
            log.info("Wrote %d files. Done", len(files))


if __name__ == "__main__":
    main()
