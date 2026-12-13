"""Read PAD-UFES-20 metadata and map it to the shared label space."""

from pathlib import Path

import numpy as np
import pandas as pd

from skinshift.data.common import CLASS_INDEX, SYMPTOMS, sample_id

DOMAIN = "pad_ufes20"
LABELS = {
    "ACK": "AK/SCC",
    "SCC": "AK/SCC",
    "BCC": "BCC",
    "SEK": "BKL/SEK",
    "MEL": "MEL",
    "NEV": "NEV",
}
LOCATIONS = {
    "FACE": "head_neck",
    "NOSE": "head_neck",
    "NECK": "head_neck",
    "EAR": "head_neck",
    "LIP": "head_neck",
    "SCALP": "head_neck",
    "CHEST": "trunk",
    "BACK": "trunk",
    "ABDOMEN": "trunk",
    "FOREARM": "upper_limb",
    "ARM": "upper_limb",
    "HAND": "upper_limb",
    "THIGH": "lower_limb",
    "FOOT": "lower_limb",
}
SYMPTOM_VALUES = {"TRUE": 1.0, "FALSE": 0.0, "UNK": np.nan}


def load(data_dir: Path) -> pd.DataFrame:
    """One row per image. Symptoms are 1/0 with `UNK` as missing."""
    root = Path(data_dir) / "PAD-UFES-20"
    meta = pd.read_csv(root / "metadata.csv", dtype=str, keep_default_na=False)
    paths = {file.name: str(file) for file in root.glob("imgs_part_*/imgs_part_*/*.png")}
    missing = set(meta["img_id"]) - set(paths)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} PAD-UFES-20 images are missing, e.g. {min(missing)}"
        )
    frame = pd.DataFrame(
        {
            "id": [sample_id(DOMAIN, i) for i in meta["img_id"]],
            "domain": DOMAIN,
            "image_id": meta["img_id"],
            "path": meta["img_id"].map(paths),
            "group": meta["patient_id"],
            "label_name": meta["diagnostic"].map(LABELS),
            "label": meta["diagnostic"].map(LABELS).map(CLASS_INDEX).astype(int),
            "original_label": meta["diagnostic"],
            "age": pd.to_numeric(meta["age"], errors="coerce"),
            "location": meta["region"].map(LOCATIONS).fillna("missing"),
            "dx_type": np.where(meta["biopsed"].eq("TRUE"), "histo", "clinical"),
            "biopsed": meta["biopsed"].eq("TRUE"),
            "fitspatrick": pd.to_numeric(meta["fitspatrick"], errors="coerce"),
        }
    )
    for symptom in SYMPTOMS:
        values = meta[symptom].str.upper()
        unknown = set(values) - set(SYMPTOM_VALUES)
        if unknown:
            raise ValueError(f"Unexpected values in {symptom}: {sorted(unknown)}")
        frame[symptom] = values.map(SYMPTOM_VALUES)
    return frame
