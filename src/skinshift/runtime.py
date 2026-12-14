"""Device setup, command-line conventions and run metadata shared by scripts."""

import argparse
import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

REPO_DIR = Path(__file__).resolve().parents[2]
LIBRARIES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "torch",
    "torchvision",
    "timm",
    "transformers",
    "xgboost",
    "tabpfn",
    "umap-learn",
    "opencv-python-headless",
    "pillow",
    "matplotlib",
)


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


def base_parser(description: str) -> argparse.ArgumentParser:
    """Arguments every script accepts (see AGENTS.md, Quy ước script)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Run a very small version.")
    parser.add_argument(
        "--inputs", type=Path, nargs="*", default=[], help="Run directories of earlier steps."
    )
    parser.add_argument(
        "--evaluate-test", action="store_true", help="Also predict and score the test splits."
    )
    return parser


def load_config(path: Path, smoke: bool) -> dict:
    """Read a JSON config. With smoke, values in its `smoke` block override the main ones."""
    config = json.loads(path.read_text())
    overrides = config.pop("smoke", {})
    if smoke:
        config.update(overrides)
    return config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit(repo_dir: Path = REPO_DIR) -> str | None:
    return _git(repo_dir, "rev-parse", "HEAD")


def _git(repo_dir: Path, *args: str) -> str | None:
    out = subprocess.run(["git", *args], cwd=repo_dir, capture_output=True, text=True, check=False)
    return out.stdout.strip() if out.returncode == 0 else None


def git_state(repo_dir: Path = REPO_DIR) -> dict:
    status = _git(repo_dir, "status", "--porcelain", "--untracked-files=no")
    return {
        "commit": git_commit(repo_dir),
        "tag": _git(repo_dir, "describe", "--tags", "--exact-match"),
        "branch": _git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def library_versions() -> dict:
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def environment(runtime: Runtime) -> dict:
    """Software and hardware facts needed to reproduce a run."""
    device = runtime.device
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "fp16": runtime.fp16,
        "cpu_count": os.cpu_count(),
        "libraries": library_versions(),
    }


def _to_builtin(value):
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_to_builtin(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _to_builtin(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_builtin(data), indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def find_input(inputs: list[Path], relative: str) -> Path:
    """Return the first `<input>/<relative>` that exists."""
    matches = find_inputs(inputs, relative)
    if not matches:
        raise FileNotFoundError(f"{relative} not found in any of --inputs: {inputs}")
    return matches[0]


def find_inputs(inputs: list[Path], pattern: str) -> list[Path]:
    """Return every file matching the glob `pattern` under any input directory."""
    found: list[Path] = []
    for directory in inputs:
        found.extend(sorted(Path(directory).glob(pattern)))
    return found


HASHED_SUFFIXES = {".csv", ".json", ".npz"}


def hash_inputs(paths: list[Path]) -> dict:
    """SHA-256 of input files; directories are walked for csv, json and npz files."""
    hashes = {}
    for path in paths:
        path = Path(path)
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for file in files:
            if file.suffix in HASHED_SUFFIXES and file.name != "run.json":
                hashes[str(file)] = sha256_file(file)
    return hashes


@dataclass
class Run:
    output_dir: Path
    config: dict
    runtime: Runtime
    log: logging.Logger
    args: argparse.Namespace

    @property
    def seed(self) -> int:
        return int(self.config["seed"])


def start_run(args: argparse.Namespace, input_files: list[Path] | None = None) -> Run:
    """Create a fresh output directory with log.txt and run.json, and seed every RNG.

    With `args.resume`, an existing directory is reused: its config must match, the log is
    appended and run.json records the resumed command under `resumes`.
    """
    output_dir: Path = args.output_dir
    resume = bool(getattr(args, "resume", False))
    config = load_config(args.config, args.smoke)
    if "seed" not in config:
        raise ValueError(f"Config {args.config} has no seed.")
    previous = None
    if output_dir.exists() and any(output_dir.iterdir()):
        if not resume:
            raise FileExistsError(f"Output directory {output_dir} already exists and is not empty.")
        previous = read_json(output_dir / "run.json")
        if previous["config"] != json.loads(json.dumps(_to_builtin(config))):
            raise ValueError("--resume needs the same config as the run being resumed.")
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(int(config["seed"]))
    runtime = resolve_runtime(args.device)

    log = logging.getLogger(output_dir.name)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(output_dir / "log.txt")):
        handler.setFormatter(formatter)
        log.addHandler(handler)

    hashed = list(args.inputs) + [args.config] + list(input_files or [])
    invocation = {
        "command": [sys.executable, *sys.argv],
        "started_utc": datetime.now(UTC).isoformat(),
        "git": git_state(),
        "input_hashes": hash_inputs(hashed),
    }
    if previous is not None:
        if previous["input_hashes"] != invocation["input_hashes"]:
            raise ValueError("--resume needs the same inputs as the run being resumed.")
        previous.setdefault("resumes", []).append(invocation)
        write_json(output_dir / "run.json", previous)
        log.info("Resuming %s", output_dir)
    else:
        write_json(
            output_dir / "run.json",
            {
                "script": Path(sys.argv[0]).name,
                **invocation,
                "args": vars(args),
                "config": config,
                "seed": config["seed"],
                "smoke": args.smoke,
                "evaluate_test": args.evaluate_test,
                "environment": environment(runtime),
            },
        )
        log.info("Output: %s", output_dir)
    return Run(output_dir=output_dir, config=config, runtime=runtime, log=log, args=args)


def finish_run(run: Run) -> None:
    meta = read_json(run.output_dir / "run.json")
    meta["finished_utc"] = datetime.now(UTC).isoformat()
    write_json(run.output_dir / "run.json", meta)
    run.log.info("Done")
