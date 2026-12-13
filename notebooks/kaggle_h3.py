"""Run the image-only H3 control with the existing private fixed-TabPFN inputs.

Locally run python notebooks/kaggle_h3.py --prepare <new kernel directory>.
Push the prepared script to Kaggle CPU. It contains the tagged code and config,
requires no network access and never loads the TabPFN checkpoint.
"""

import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

TAG = "results-v1.7"
SCRIPT = "scripts/train_fixed_head.py"
CONFIG = "configs/train_fixed_head_h3.json"
INPUT = "trnhieu/skinshift-fixed-tabpfn-inputs"


def prepare(directory: Path) -> None:
    """Build a private, offline kernel from the immutable source snapshot."""
    repo = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(["git", "rev-list", "-1", TAG], cwd=repo, text=True).strip()
    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", commit, "src/skinshift", SCRIPT, CONFIG], cwd=repo
    )
    runner = subprocess.check_output(["git", "show", f"{commit}:notebooks/kaggle_h3.py"], cwd=repo)
    directory.mkdir(parents=True, exist_ok=False)
    name = "kaggle_h3.py"
    prefix = f"COMMIT = {commit!r}\nARCHIVE = {base64.b64encode(archive)!r}\n"
    (directory / name).write_bytes(prefix.encode() + runner)
    metadata = {
        "id": "trnhieu/skinshift-h3-image-only",
        "title": "skinshift-h3-image-only",
        "code_file": name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [INPUT],
    }
    (directory / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def run(commit: str, archive: bytes) -> None:
    root = Path("/tmp/skinshift-h3")
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(archive))) as files:
        files.extractall(root)
    inputs = Path("/kaggle/input")
    (features,) = [p.parent.parent for p in inputs.rglob("siglip2_base.npy")]
    (e1,) = [
        p.parent
        for p in inputs.rglob("metrics.json")
        if "main_backbone" in json.loads(p.read_text())
    ]
    config = json.loads((root / CONFIG).read_text())
    hashes = {}
    for name in config["backbones"]:
        path = features / "features" / f"{name}.npy"
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    output = Path("/kaggle/working/runs") / f"train_fixed_head-{stamp}"
    env = dict(os.environ, PYTHONPATH=str(root / "src"), SKINSHIFT_COMMIT=commit)
    subprocess.run(
        [
            sys.executable,
            str(root / SCRIPT),
            "--data-dir",
            str(features),
            "--e1-run",
            str(e1),
            "--config",
            str(root / CONFIG),
            "--output-dir",
            str(output),
            "--device",
            "cpu",
            "--evaluate-test",
        ],
        env=env,
        cwd=root,
        check=True,
    )
    source = {"commit": commit, "tag": TAG, "dataset": INPUT, "features_sha256": hashes}
    (output / "source.json").write_text(json.dumps(source, indent=2))
    print(json.loads((output / "metrics.json").read_text())["h3"]["pairs"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--prepare"]:
        prepare(Path(sys.argv[2]))
    else:
        run(globals()["COMMIT"], globals()["ARCHIVE"])
