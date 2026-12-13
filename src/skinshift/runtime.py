"""Device setup, torchrun process groups and run metadata shared by training scripts."""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import random
import shlex
import subprocess
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

DIST_TIMEOUT = timedelta(hours=10)


@dataclass(frozen=True)
class Runtime:
    device: torch.device
    world_size: int
    local_rank: int

    @property
    def distributed(self) -> bool:
        return self.world_size > 1

    @property
    def rank(self) -> int:
        """Global rank. Valid inside process_group()."""
        return dist.get_rank() if self.distributed else 0

    @property
    def is_main(self) -> bool:
        """True on the one process that writes files. Valid inside process_group()."""
        return not self.distributed or dist.get_rank() == 0

    @property
    def fp16(self) -> bool:
        return self.device.type == "cuda"


def resolve_runtime(device_type: str) -> Runtime:
    """Read the torchrun environment and check that the requested device can host it."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and device_type != "cuda":
        raise ValueError("Use --device cuda to run with multiple processes.")
    if device_type == "cuda" and torch.cuda.device_count() < world_size:
        found = torch.cuda.device_count()
        raise ValueError(f"CUDA run needs {world_size} visible GPU(s); found {found}.")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}" if device_type == "cuda" else "cpu")
    return Runtime(device, world_size, local_rank)


@contextmanager
def process_group(runtime: Runtime) -> Iterator[None]:
    """Bind this process to its GPU and, under torchrun, join the NCCL process group."""
    if runtime.device.type == "cuda":
        torch.cuda.set_device(runtime.device)
    if not runtime.distributed:
        yield
        return
    # Processes may finish their share of jobs hours apart; the default 30 min timeout
    # would kill the one still waiting at the final gather.
    dist.init_process_group("nccl", timeout=DIST_TIMEOUT)
    try:
        yield
        dist.barrier(device_ids=[runtime.local_rank])
    finally:
        dist.destroy_process_group()


def barrier(runtime: Runtime) -> None:
    """Wait for every process. No-op outside torchrun."""
    if runtime.distributed:
        dist.barrier(device_ids=[runtime.local_rank] if runtime.device.type == "cuda" else None)


def shard[T](items: Sequence[T], runtime: Runtime) -> list[T]:
    """Items this process handles: every world_size-th item starting at its rank."""
    return list(items[runtime.rank :: runtime.world_size])


def _git(repo_dir: Path, *args: str) -> str | None:
    out = subprocess.run(["git", *args], cwd=repo_dir, capture_output=True, text=True, check=False)
    return out.stdout.strip() if out.returncode == 0 else None


def git_commit(repo_dir: Path) -> str | None:
    return _git(repo_dir, "rev-parse", "HEAD") or None


def git_state(repo_dir: Path) -> dict:
    """Commit, tag pointing at HEAD and whether tracked files differ from HEAD."""
    status = _git(repo_dir, "status", "--porcelain", "--untracked-files=no")
    return {
        "commit": git_commit(repo_dir),
        "tags": (_git(repo_dir, "tag", "--points-at", "HEAD") or "").split(),
        "dirty": None if status is None else bool(status),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def environment(runtime: Runtime) -> dict:
    """Software and hardware facts needed to reproduce a run."""
    device = runtime.device
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "world_size": runtime.world_size,
        "fp16": runtime.fp16,
    }


LIBRARIES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "xgboost",
    "tabpfn",
    "torch",
    "torchvision",
    "timm",
    "transformers",
    "tensorflow",
    "opencv-python-headless",
    "opencv-python",
    "umap-learn",
    "matplotlib",
)


def library_versions() -> dict[str, str]:
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def kaggle_info() -> dict | None:
    """Kernel slug and mounted inputs when running inside a Kaggle kernel."""
    if not Path("/kaggle/input").is_dir():
        return None
    return {
        "kernel": os.environ.get("SKINSHIFT_KERNEL"),
        "run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
        "inputs": sorted(str(p) for p in Path("/kaggle/input").glob("*")),
    }


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=json_default) + "\n")


def json_default(value: Any) -> Any:
    """JSON encoder fallback for numpy scalars, arrays and paths."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialise {type(value).__name__} to JSON.")


def base_parser(description: str, evaluate_test: bool = False) -> argparse.ArgumentParser:
    """Arguments every script accepts (AGENTS.md, script conventions)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Very small run to test the code.")
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="*",
        default=[],
        help="Output directories of earlier runs (on Kaggle: /kaggle/input).",
    )
    if evaluate_test:
        parser.add_argument("--evaluate-test", action="store_true")
    return parser


def find_input(inputs: Sequence[Path], pattern: str) -> Path:
    """First file matching a glob pattern below any of the input directories."""
    for root in inputs:
        matches = sorted(root.rglob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No {pattern} below {[str(p) for p in inputs]}.")


def find_inputs(inputs: Sequence[Path], pattern: str) -> list[Path]:
    """Every file matching a glob pattern below the input directories."""
    return sorted({m for root in inputs for m in root.rglob(pattern)})


def load_config(path: Path, smoke: bool) -> dict:
    """Read a JSON config; with --smoke, values under "smoke" override the top level."""
    config = json.loads(path.read_text())
    overrides = config.pop("smoke", {})
    if smoke:
        config.update(overrides)
    return config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def start_run(
    args: argparse.Namespace,
    config: dict,
    runtime: Runtime | None = None,
    inputs: Sequence[Path] = (),
) -> logging.Logger:
    """Create the output directory, log.txt and run.json, and seed every RNG.

    Only the main process writes files. `inputs` are hashed into run.json.
    """
    runtime = runtime or Runtime(torch.device("cpu"), 1, 0)
    seed_everything(int(config["seed"]) + runtime.rank)
    logger = logging.getLogger("skinshift")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if not runtime.is_main:
        logger.setLevel(logging.WARNING)
        return logger
    out: Path = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory {out} is not empty; use a new one.")
    out.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out / "log.txt")
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    repo = Path(__file__).resolve().parents[2]
    info = {
        "started": datetime.now(UTC).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "config": config,
        "seed": config["seed"],
        "git": git_state(repo),
        "environment": environment(runtime),
        "libraries": library_versions(),
        "kaggle": kaggle_info(),
        "inputs": {str(p): sha256_file(p) for p in inputs},
    }
    write_json(out / "run.json", info)
    logger.info("Run %s, commit %s", out, info["git"]["commit"])
    return logger
