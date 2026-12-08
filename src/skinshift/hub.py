"""Locate pretrained weights: a local copy when SKINSHIFT_MODEL_DIR has one, else the Hub.

Offline runs (for example a Kaggle kernel without access to gated repositories) point
SKINSHIFT_MODEL_DIR at a folder holding one sub-folder per repository, named
`<owner>--<name>`, with the files of that repository.
"""

import os
from pathlib import Path


def local_dir(repo_id: str) -> Path | None:
    root = os.environ.get("SKINSHIFT_MODEL_DIR")
    if not root:
        return None
    path = Path(root) / repo_id.replace("/", "--")
    return path if path.is_dir() else None


def model_source(repo_id: str) -> str:
    """Argument for from_pretrained: the local folder if present, else the repository id."""
    path = local_dir(repo_id)
    return str(path) if path else repo_id


def hub_file(repo_id: str, filename: str) -> str:
    """Path of one file of a repository, local copy first."""
    path = local_dir(repo_id)
    if path and (path / filename).is_file():
        return str(path / filename)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id, filename)
