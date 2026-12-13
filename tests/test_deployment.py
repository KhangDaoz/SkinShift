import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from skinshift.data.labels import CLASSES


def test_mel_flags_count_alternate_diagnoses_and_repeated_patients(tmp_path):
    """Only one MEL is covered. Two more are flagged by BCC or AK/SCC."""
    root = Path(__file__).resolve().parents[1]
    data = tmp_path / "e1"
    (data / "predictions").mkdir(parents=True)
    (data / "metrics.json").write_text(json.dumps({"main_backbone": "toy", "backbones": ["toy"]}))
    truth = ["MEL"] * 13 + ["NEV", "BCC"]
    samples = pd.DataFrame(
        {
            "dataset": "PAD-UFES-20",
            "split": ["calib"] * 9 + ["test"] * 6,
            "group_id": [*range(9), 10, 10, 11, 12, 13, 14],
            "y": [CLASSES.index(label) for label in truth],
        }
    )
    samples.to_csv(data / "samples.csv", index=False)
    guesses = ["MEL"] * 9 + ["MEL", "BCC", "AK/SCC", "NEV", "BCC", "BCC"]
    probs = np.eye(len(CLASSES))[[CLASSES.index(label) for label in guesses]]
    for model in ("source", "source_prior", "target"):
        np.save(data / "predictions" / f"toy__{model}.npy", probs)
    output = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/analyze_deployment.py"),
            "--data-dir",
            str(data),
            "--config",
            str(root / "configs/analyze_deployment.json"),
            "--output-dir",
            str(output),
            "--device",
            "cpu",
            "--smoke",
            "--evaluate-test",
        ],
        check=True,
    )
    s3 = json.loads((output / "metrics.json").read_text())["conformal"]["source/lac/marginal"]
    assert s3["mel_counts"] == {
        "n_images": 4,
        "n_patients": 3,
        "covered": 1,
        "flagged": 3,
        "flagged_without_mel": 2,
        "unflagged": 1,
    }
    assert s3["flag_sensitivity/MEL"]["value"] == pytest.approx(3 / 4)
    assert s3["coverage/MEL"]["value"] == pytest.approx(1 / 4)
    assert s3["flag_sensitivity"]["value"] == pytest.approx(4 / 5)
