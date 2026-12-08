"""Run the whole SkinShift pipeline in one Kaggle kernel pushed with the Kaggle CLI.

The kernel clones the public repository at GIT_REF. Attached Kaggle datasets: the gated
model weights (one folder per Hugging Face repository, named <owner>--<name>), HAM10000 and
PAD-UFES-20. Results go to /kaggle/working/runs/<script>-<time>/.
Steps run in order and the kernel stops at the first failure.
"""

import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
DEVICE = "cuda"
REPO_URL = "https://github.com/KhangDaoz/SkinShift.git"
GIT_REF = "exp/trial-full-pipeline"  # Branch or commit; pin a commit or tag for report runs.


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
models = find_one("facebook--dinov3-vitb16-pretrain-lvd1689m").parent
ham_meta = find_one("HAM10000_metadata.csv")
pad_meta = find_one("metadata.csv", lambda p: "img_id" in p.open().readline())

# Data root outside /kaggle/working so Kaggle does not copy the images into the output.
data = Path("/tmp/skinshift-data")
data.mkdir(exist_ok=True)
for name, target in (("HAM10000", ham_meta.parent), ("PAD-UFES-20", pad_meta.parent)):
    link = data / name
    if not link.exists():
        link.symlink_to(target, target_is_directory=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn>=6.0"], check=True)
env = dict(
    os.environ,
    PYTHONPATH=str(code / "src"),
    SKINSHIFT_MODEL_DIR=str(models),
    SKINSHIFT_COMMIT=commit,
    PYTHONWARNINGS="ignore",
)
stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
runs = WORKING / "runs"
out = {
    name: runs / f"{name}-{stamp}"
    for name in (
        "prepare_splits",
        "extract_features",
        "train_domain_shift",
        "train_clinical",
        "evaluate_conformal",
        "analyze_errors",
    )
}


def run(script: str, *args: str) -> None:
    command = [
        sys.executable,
        f"scripts/{script}.py",
        "--output-dir",
        str(out[script]),
        "--config",
        f"configs/{script}.json",
        "--device",
        DEVICE,
        *args,
    ]
    print(f"\n=== {script} ({datetime.now(UTC):%H:%M:%S})", flush=True)
    subprocess.run(command, cwd=code, env=env, check=True)


run("prepare_splits", "--data-dir", str(data))
run(
    "extract_features",
    "--data-dir",
    str(data),
    "--samples",
    str(out["prepare_splits"] / "samples.csv"),
)
run("train_domain_shift", "--data-dir", str(out["extract_features"]), "--evaluate-test")
run(
    "evaluate_conformal",
    "--data-dir",
    str(out["train_domain_shift"]),
    "--evaluate-test",
)
run(
    "analyze_errors",
    "--data-dir",
    str(out["extract_features"]),
    "--e1-run",
    str(out["train_domain_shift"]),
    "--images-dir",
    str(data),
    "--evaluate-test",
)
run(
    "train_clinical",
    "--data-dir",
    str(out["extract_features"]),
    "--e1-run",
    str(out["train_domain_shift"]),
    "--evaluate-test",
)
print("\nDone.", {name: str(path) for name, path in out.items()})
