"""Device setup, torchrun process groups and run metadata shared by training scripts."""

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Runtime:
    device: torch.device
    world_size: int
    local_rank: int

    @property
    def distributed(self) -> bool:
        return self.world_size > 1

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
    dist.init_process_group("nccl")
    try:
        yield
        dist.barrier(device_ids=[runtime.local_rank])
    finally:
        dist.destroy_process_group()


def git_commit(repo_dir: Path) -> str | None:
    """HEAD of the repository, or SKINSHIFT_COMMIT for a code copy without .git."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, check=False
    )
    return head.stdout.strip() or os.environ.get("SKINSHIFT_COMMIT") or None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(runtime: Runtime) -> dict:
    """Software and hardware facts needed to reproduce a run."""
    from importlib import metadata

    device = runtime.device
    libraries = {}
    for name in ("numpy", "scikit-learn", "xgboost", "timm", "transformers", "tabpfn"):
        try:
            libraries[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            libraries[name] = None
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "world_size": runtime.world_size,
        "fp16": runtime.fp16,
        "libraries": libraries,
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")
