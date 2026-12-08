"""Read PAD-UFES-20 metadata and map it to the shared schema."""

from pathlib import Path

import numpy as np
import pandas as pd

from skinshift.data.labels import PAD_SITE_TO_GROUP, PAD_TO_COMMON

DATASET = "PAD-UFES-20"

SYMPTOM_FIELDS: tuple[str, ...] = ("itch", "grew", "hurt", "changed", "bleed", "elevation")
"""Fields recorded for every class. `UNK` becomes missing."""

CLASS_MISSING_FIELDS: tuple[str, ...] = (
    "smoke",
    "drink",
    "background_father",
    "background_mother",
    "pesticide",
    "gender",
    "skin_cancer_history",
    "cancer_history",
    "has_piped_water",
    "has_sewage_system",
    "fitspatrick",
    "diameter_1",
    "diameter_2",
)
"""Fields missing only for ACK, NEV and SEK: their missingness reveals the label."""


def _flag(column: pd.Series) -> pd.Series:
    text = column.astype(str).str.upper()
    return text.map({"TRUE": 1.0, "FALSE": 0.0}).astype(float)


def load_pad_ufes_20(root: Path) -> pd.DataFrame:
    """One row per image, with paths relative to `root.parent`.

    Shared columns match load_ham10000. Extra columns: patient_id, the symptom fields,
    fitzpatrick (descriptive only), biopsied and label_source.
    """
    meta = pd.read_csv(root / "metadata.csv")
    paths = {path.name: path for path in root.glob("imgs_part_*/**/*.png")}
    missing = set(meta["img_id"]) - set(paths)
    if missing:
        raise FileNotFoundError(f"{len(missing)} PAD-UFES-20 images are missing.")
    biopsied = _flag(meta["biopsed"])
    frame = pd.DataFrame(
        {
            "dataset": DATASET,
            "image_id": meta["img_id"].str.removesuffix(".png"),
            "image_path": [str(paths[name].relative_to(root.parent)) for name in meta["img_id"]],
            "group_id": DATASET + ":" + meta["patient_id"],
            "label": meta["diagnostic"].map(PAD_TO_COMMON),
            "source_label": meta["diagnostic"],
            "age": meta["age"].astype(float),
            "sex": meta["gender"].str.lower(),
            "site": meta["region"].map(PAD_SITE_TO_GROUP),
            "label_source": np.where(biopsied == 1.0, "histo", "clinical"),
            "patient_id": meta["patient_id"],
            "lesion_id": meta["lesion_id"].astype(str),
            "fitzpatrick": meta["fitspatrick"].astype(float),
            "biopsied": biopsied,
        }
    )
    for field in SYMPTOM_FIELDS:
        frame[field] = _flag(meta[field])
    if frame["label"].isna().any():
        raise ValueError("PAD-UFES-20 has a diagnostic outside the label map.")
    return frame
