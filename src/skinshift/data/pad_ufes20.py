"""Read PAD-UFES-20 metadata and map it to the shared five-class label space."""

from pathlib import Path

import numpy as np
import pandas as pd

from skinshift.data.common import MISSING_SITE, SYMPTOMS, find_file, index_images

LABEL_MAP = {
    "ACK": "AK/SCC",
    "SCC": "AK/SCC",
    "BCC": "BCC",
    "SEK": "BKL/SEK",
    "MEL": "MEL",
    "NEV": "NEV",
}

SITE_MAP = {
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


def _symptom(values: pd.Series) -> np.ndarray:
    """TRUE/FALSE become 1/0; UNK and blanks become NaN for train-fitted imputation."""
    mapped = values.astype(str).str.upper().map({"TRUE": 1.0, "FALSE": 0.0})
    return mapped.to_numpy(dtype=float)


def load(data_dir: Path) -> pd.DataFrame:
    """Return one row per image with shared columns, symptoms and subgroup fields."""
    meta_path = find_file(data_dir, "metadata.csv", must_contain="patient_id")
    meta = pd.read_csv(meta_path)
    unknown = sorted(set(meta["diagnostic"]) - set(LABEL_MAP))
    if unknown:
        raise ValueError(f"Unexpected PAD-UFES-20 diagnostics: {unknown}.")
    images = index_images(meta_path.parent, ".png")
    stems = meta["img_id"].str.removesuffix(".png")
    missing = sorted(set(stems) - set(images))
    if missing:
        raise FileNotFoundError(f"{len(missing)} PAD-UFES-20 images not found, e.g. {missing[:3]}.")
    frame = pd.DataFrame(
        {
            "image_id": stems.to_numpy(),
            "group": meta["patient_id"].to_numpy(),
            "label": meta["diagnostic"].map(LABEL_MAP).to_numpy(),
            "original_label": meta["diagnostic"].to_numpy(),
            "age": meta["age"].astype(float).where(lambda a: a > 0, np.nan).to_numpy(),
            "site": meta["region"].map(SITE_MAP).fillna(MISSING_SITE).to_numpy(),
            "fitzpatrick": meta["fitspatrick"].to_numpy(),
            "biopsed": meta["biopsed"].astype(str).str.upper().eq("TRUE").to_numpy(),
            "path": [str(images[s].relative_to(data_dir)) for s in stems],
        }
    )
    for name in SYMPTOMS:
        frame[name] = _symptom(meta[name])
    return frame.reset_index(drop=True)
