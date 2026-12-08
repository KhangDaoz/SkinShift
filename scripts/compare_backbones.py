"""H3: do backbones differ in how much they lose under domain shift?

--data-dir is a train_domain_shift.py run made with --evaluate-test. For every pair of
backbones the script computes, on the PAD-UFES-20 test set, the paired bootstrap interval of
the difference between their drops, drop = BA(target model) - BA(source model).
Output: metrics.json.
"""

import json
from itertools import combinations

import numpy as np
import pandas as pd

from skinshift.cli import base_parser, load_config, seed_everything, start_run, write_run_info
from skinshift.evaluation.metrics import bootstrap, classification_metrics
from skinshift.experiment import save_json, split_indices, with_smoke
from skinshift.runtime import resolve_runtime


def main() -> None:
    args = base_parser(__doc__, selects_models=True).parse_args()
    raw_config = load_config(args.config)
    config = with_smoke(raw_config, args.smoke)
    runtime = resolve_runtime("cpu")  # No PyTorch work here; --device is accepted and ignored.
    seed_everything(config["seed"])
    if not args.evaluate_test:
        raise SystemExit("This comparison is defined on the test set; pass --evaluate-test.")
    output_dir = start_run(args.output_dir)

    e1 = json.loads((args.data_dir / "metrics.json").read_text())
    samples = pd.read_csv(args.data_dir / "samples.csv", low_memory=False)
    test = split_indices(samples)["pad_test"]
    y = samples["y"].to_numpy()[test]
    groups = samples["group_id"].to_numpy()[test]
    preds = {
        (b, m): np.load(args.data_dir / "predictions" / f"{b}__{m}.npy")[test].argmax(1)
        for b in e1["backbones"]
        for m in ("source", "target")
    }

    def ba(idx, b, m):
        return classification_metrics(y[idx], preds[(b, m)][idx])["balanced_accuracy"]

    metrics: dict = {"pairs": {}}
    for a, b in combinations(e1["backbones"], 2):

        def statistic(idx, a=a, b=b):
            drop_a = ba(idx, a, "target") - ba(idx, a, "source")
            drop_b = ba(idx, b, "target") - ba(idx, b, "source")
            return {
                "drop_difference": drop_a - drop_b,
                "source_difference": ba(idx, a, "source") - ba(idx, b, "source"),
            }

        metrics["pairs"][f"{a} - {b}"] = bootstrap(
            statistic, len(y), groups, config["bootstrap"], config["seed"]
        )
    save_json(output_dir / "metrics.json", metrics)
    write_run_info(output_dir, args, raw_config, runtime, [args.data_dir / "metrics.json"])


if __name__ == "__main__":
    main()
