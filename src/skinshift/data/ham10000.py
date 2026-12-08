"""Read HAM10000 metadata and map it to the shared schema."""

from pathlib import Path

import numpy as np
import pandas as pd

from skinshift.data.labels import HAM_SITE_TO_GROUP, HAM_TO_COMMON

DATASET = "HAM10000"


def load_ham10000(root: Path) -> pd.DataFrame:
    """One row per image kept in the study, with paths relative to `root.parent`.

    Columns: dataset, image_id, image_path, group_id, label, source_label, age, sex, site,
    label_source.
    """
    meta = pd.read_csv(root / "HAM10000_metadata.csv")
    # Folder names differ between copies (ham10000_images_part_1, HAM10000_images_part_1).
    paths = {path.stem: path for path in sorted(root.rglob("ISIC_*.jpg"))}
    if not set(meta["image_id"]) <= set(paths):
        raise FileNotFoundError(f"Some of the {len(meta)} HAM10000 images are missing.")
    meta = meta[meta["dx"].isin(HAM_TO_COMMON)].copy()
    age = meta["age"].astype(float)
    sex = meta["sex"].where(meta["sex"].isin(["male", "female"]))
    return pd.DataFrame(
        {
            "dataset": DATASET,
            "image_id": meta["image_id"],
            "image_path": [
                str(paths[image_id].relative_to(root.parent)) for image_id in meta["image_id"]
            ],
            "group_id": DATASET + ":" + meta["lesion_id"],
            "label": meta["dx"].map(HAM_TO_COMMON),
            "source_label": meta["dx"],
            # Age 0 appears 39 times next to adult-looking lesions; treat it as missing.
            "age": age.where(age > 0, np.nan),
            "sex": sex,
            "site": meta["localization"].map(HAM_SITE_TO_GROUP),
            "label_source": meta["dx_type"],
        }
    ).reset_index(drop=True)
