"""Evaluate melanoma flags on Kaggle CPU without retraining or network access.

Locally: python notebooks/kaggle_mel.py --prepare <E1 run> <new staging directory>
Upload the resulting directory as a private Kaggle dataset with --dir-mode zip.
Attach that dataset to a private script kernel running this file with no arguments.
"""

import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

GIT_REF = "results-v1.6"
SCRIPT = "scripts/analyze_deployment.py"
CONFIG = "configs/analyze_deployment.json"


def prepare(e1: Path, staging: Path) -> None:
    """Package the tagged evaluator and only PAD calibration/test inputs."""
    import numpy as np
    import pandas as pd

    repo = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(
        ["git", "rev-list", "-1", GIT_REF], cwd=repo, text=True
    ).strip()
    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", commit, "src/skinshift", SCRIPT, CONFIG], cwd=repo
    )
    staging.mkdir(parents=True, exist_ok=False)
    bundle = staging / "skinshift_mel"
    with zipfile.ZipFile(io.BytesIO(archive)) as files:
        files.extractall(bundle)

    data = bundle / "e1"
    (data / "predictions").mkdir(parents=True)
    samples = pd.read_csv(e1 / "samples.csv", usecols=["dataset", "split", "y", "group_id"])
    keep = (samples["dataset"] == "PAD-UFES-20") & samples["split"].isin(["calib", "test"])
    pad = samples.loc[keep].copy()
    if set(pad["split"]) != {"calib", "test"} or pad["group_id"].isna().any():
        raise ValueError("Expected PAD calibration and test data with patient groups.")
    # Keep the ordering of groups for reproducible bootstrap draws without exporting IDs.
    pad["group_id"] = pd.factorize(pad["group_id"], sort=True)[0]
    pad.to_csv(data / "samples.csv", index=False)
    metrics = json.loads((e1 / "metrics.json").read_text(encoding="utf-8"))
    info = {"main_backbone": metrics["main_backbone"], "backbones": list(metrics["backbones"])}
    (data / "metrics.json").write_text(json.dumps(info), encoding="utf-8")
    for backbone in info["backbones"]:
        for model in ("source", "source_prior", "target"):
            path = Path("predictions") / f"{backbone}__{model}.npy"
            probs = np.load(e1 / path, allow_pickle=False)
            np.save(data / path, probs[keep.to_numpy()])
    manifest = {
        "tag": GIT_REF,
        "commit": commit,
        "e1_run": e1.name,
        "e1_metrics_sha256": hashlib.sha256((e1 / "metrics.json").read_bytes()).hexdigest(),
    }
    (bundle / "skinshift_mel.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    if sys.argv[1:2] == ["--prepare"]:
        prepare(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    manifests = list(Path("/kaggle/input").rglob("skinshift_mel.json"))
    if len(manifests) != 1:
        raise RuntimeError(f"Expected one MEL input bundle, found {len(manifests)}.")
    root = manifests[0].parent
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    if manifest["tag"] != GIT_REF:
        raise ValueError("The input bundle does not match the expected Git tag.")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    output = Path("/kaggle/working/runs") / f"analyze_deployment-{stamp}"
    env = dict(os.environ, PYTHONPATH=str(root / "src"), SKINSHIFT_COMMIT=manifest["commit"])
    subprocess.run(
        [
            sys.executable,
            str(root / SCRIPT),
            "--data-dir",
            str(root / "e1"),
            "--config",
            str(root / CONFIG),
            "--output-dir",
            str(output),
            "--device",
            "cpu",
            "--evaluate-test",
        ],
        env=env,
        check=True,
    )
    (output / "source.json").write_bytes(manifests[0].read_bytes())
    results = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    print("S3 LAC:", results["conformal"]["source/lac/marginal"]["mel_counts"])


if __name__ == "__main__":
    main()
