"""Run the fixed-TabPFN control (train_fixed_head.py) in a Kaggle kernel pushed with the CLI.

The kernel clones the public repository at GIT_REF. One attached private dataset holds the
TabPFN v2.5 checkpoint in a folder named Prior-Labs--tabpfn_2_5, the extract_features run of
the main pipeline (features/*.npy, samples.csv) and the metrics.json of its
train_domain_shift run. Results go to /kaggle/working/runs/train_fixed_head-<time>/.
"""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
REPO_URL = "https://github.com/KhangDaoz/SkinShift.git"
GIT_REF = "results-v1.5"


def find_one(pattern: str, check=lambda path: True) -> Path:
    hits = [path for path in sorted(INPUT.rglob(pattern)) if check(path)]
    if not hits:
        raise FileNotFoundError(f"No input matches {pattern}.")
    return hits[0]


code = Path("/tmp/skinshift-repo")
if not code.exists():
    subprocess.run(["git", "clone", "-q", REPO_URL, str(code)], check=True)
subprocess.run(["git", "checkout", "-q", GIT_REF], cwd=code, check=True)
commit = subprocess.run(
    ["git", "rev-parse", "HEAD"], cwd=code, capture_output=True, text=True, check=True
).stdout.strip()
print("Code at", commit, flush=True)

models = find_one("Prior-Labs--tabpfn_2_5", lambda p: p.is_dir()).parent
features = find_one("siglip2_base.npy").parent.parent
e1_run = find_one("metrics.json", lambda p: "main_backbone" in json.loads(p.read_text())).parent
print("Inputs:", models, features, e1_run, flush=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn>=6.0"], check=True)
env = dict(
    os.environ,
    PYTHONPATH=str(code / "src"),
    SKINSHIFT_MODEL_DIR=str(models),
    SKINSHIFT_COMMIT=commit,
    PYTHONWARNINGS="ignore",
)
output = WORKING / "runs" / f"train_fixed_head-{datetime.now(UTC):%Y%m%dT%H%M%S}"
command = [
    sys.executable,
    "scripts/train_fixed_head.py",
    "--data-dir",
    str(features),
    "--e1-run",
    str(e1_run),
    "--output-dir",
    str(output),
    "--config",
    "configs/train_fixed_head_tabpfn.json",
    "--device",
    "cuda",
    "--evaluate-test",
]
subprocess.run(command, cwd=code, env=env, check=True)
print("\nDone.", output)
