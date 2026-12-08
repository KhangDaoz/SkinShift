"""Argument parsing and run bookkeeping shared by every script in scripts/."""

import argparse
import json
import random
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from skinshift.runtime import Runtime, environment, git_commit, sha256_file, write_json

REPO_DIR = Path(__file__).resolve().parents[2]


def base_parser(description: str, *, selects_models: bool = False) -> argparse.ArgumentParser:
    """Parser with the arguments every script accepts (see AGENTS.md)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Run a very small version.")
    if selects_models:
        parser.add_argument(
            "--evaluate-test", action="store_true", help="Score the held-out test sets."
        )
    return parser


def load_config(path: Path) -> dict:
    return json.loads(path.read_text())


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def start_run(output_dir: Path) -> Path:
    """Create a fresh output directory. Refuse to reuse one so earlier runs stay intact."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def write_run_info(
    output_dir: Path,
    args: argparse.Namespace,
    config: dict,
    runtime: Runtime,
    data_files: list[Path],
) -> None:
    """Write run.json: commit, arguments, config, environment and input data hashes."""
    write_json(
        output_dir / "run.json",
        {
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            "commit": git_commit(REPO_DIR),
            "args": {key: str(value) for key, value in vars(args).items()},
            "config": config,
            "environment": environment(runtime),
            "data": {str(path): sha256_file(path) for path in data_files},
        },
    )
