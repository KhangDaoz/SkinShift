"""Read HAM10000 metadata and map it to the shared label space."""

from pathlib import Path

import numpy as np
import pandas as pd

from skinshift.data.common import CLASS_INDEX, sample_id

DOMAIN = "ham10000"
LABELS = {"akiec": "AK/SCC", "bcc": "BCC", "bkl": "BKL/SEK", "mel": "MEL", "nv": "NEV"}
LOCATIONS = {
    "face": "head_neck",
    "scalp": "head_neck",
    "ear": "head_neck",
    "neck": "head_neck",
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
    """One row per image; `vasc` and `df` are dropped. Age 0 is treated as missing."""
    root = Path(data_dir) / "HAM10000"
    meta = pd.read_csv(root / "HAM10000_metadata.csv")
    meta = meta[meta["dx"].isin(LABELS)].reset_index(drop=True)
    paths = {}
    for part in ("ham10000_images_part_1", "ham10000_images_part_2"):
        for file in (root / part).glob("*.jpg"):
            paths[file.stem] = str(file)
    missing = set(meta["image_id"]) - set(paths)
    if missing:
        raise FileNotFoundError(f"{len(missing)} HAM10000 images are missing, e.g. {min(missing)}")
    age = meta["age"].astype(float)
    return pd.DataFrame(
        {
            "id": [sample_id(DOMAIN, i) for i in meta["image_id"]],
            "domain": DOMAIN,
            "image_id": meta["image_id"],
            "path": meta["image_id"].map(paths),
            "group": meta["lesion_id"],
            "label_name": meta["dx"].map(LABELS),
            "label": meta["dx"].map(LABELS).map(CLASS_INDEX).astype(int),
            "original_label": meta["dx"],
            "age": age.where(age > 0, np.nan),
            "location": meta["localization"].map(LOCATIONS).fillna("missing"),
            "dx_type": meta["dx_type"],
            "biopsed": meta["dx_type"].eq("histo"),
            "fitspatrick": np.nan,
        }
    )
