"""Read HAM10000 metadata and map it to the shared five-class label space."""

from pathlib import Path

import numpy as np
import pandas as pd

from skinshift.data.common import MISSING_SITE, find_file, index_images

LABEL_MAP = {"akiec": "AK/SCC", "bcc": "BCC", "bkl": "BKL/SEK", "mel": "MEL", "nv": "NEV"}

SITE_MAP = {
    "face": "head_neck",
    "scalp": "head_neck",
    "neck": "head_neck",
    "ear": "head_neck",
    "back": "trunk",
    "trunk": "trunk",
    "abdomen": "trunk",
    "chest": "trunk",
    "upper extremity": "upper_limb",
    "hand": "upper_limb",
    "lower extremity": "lower_limb",
    "foot": "lower_limb",
    "genital": "other",
    "acral": "other",
}


def load(data_dir: Path) -> pd.DataFrame:
    """Return one row per kept image with columns shared by both domains.

    Drops `df` and `vasc`. Age 0 and missing age become NaN; `unknown` site becomes `missing`.
    """
    meta_path = find_file(data_dir, "HAM10000_metadata.csv")
    meta = pd.read_csv(meta_path)
    meta = meta[meta["dx"].isin(LABEL_MAP)].copy()
    images = index_images(meta_path.parent, ".jpg")
    missing = sorted(set(meta["image_id"]) - set(images))
    if missing:
        raise FileNotFoundError(f"{len(missing)} HAM10000 images not found, e.g. {missing[:3]}.")
    age = meta["age"].astype(float).where(lambda a: a > 0, np.nan)
    return pd.DataFrame(
        {
            "image_id": meta["image_id"].to_numpy(),
            "group": meta["lesion_id"].to_numpy(),
            "label": meta["dx"].map(LABEL_MAP).to_numpy(),
            "original_label": meta["dx"].to_numpy(),
            "age": age.to_numpy(),
            "site": meta["localization"].map(SITE_MAP).fillna(MISSING_SITE).to_numpy(),
            "sex": meta["sex"].to_numpy(),
            "path": [str(images[i].relative_to(data_dir)) for i in meta["image_id"]],
        }
    ).reset_index(drop=True)
