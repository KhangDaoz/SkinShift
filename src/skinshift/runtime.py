"""Device setup and run metadata shared by scripts."""

import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class Runtime:
    device: torch.device

    @property
    def fp16(self) -> bool:
        return self.device.type == "cuda"


def resolve_runtime(device_type: str) -> Runtime:
    """Check that the requested device is available and bind this process to it."""
    if device_type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but no GPU is visible.")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        return Runtime(device)
    if device_type == "cpu":
        return Runtime(torch.device("cpu"))
    raise ValueError(f"Unknown device type: {device_type!r}. Use 'cpu' or 'cuda'.")


def git_commit(repo_dir: Path) -> str | None:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, check=False
    )
    return head.stdout.strip() or None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(runtime: Runtime) -> dict:
    """Software and hardware facts needed to reproduce a run."""
    device = runtime.device
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "fp16": runtime.fp16,
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")
