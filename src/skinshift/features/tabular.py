"""Turn image features and clinical fields into one table row per image."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from skinshift.data.labels import SITE_GROUPS, class_index
from skinshift.data.pad_ufes_20 import SYMPTOM_FIELDS

CLINICAL_SETS: dict[str, tuple[str, ...]] = {
    "none": (),
    "common": ("age", "site"),
    "pad": ("age", "site", *SYMPTOM_FIELDS),
}
"""Clinical field sets: shared by both datasets, or shared plus PAD-UFES-20 symptoms.

Sex and the PAD-UFES-20 fields missing only for ACK, NEV and SEK are left out
(docs/decisions/0002-truong-lam-sang.md).
"""


def load_samples(run_dir: Path) -> pd.DataFrame:
    """samples.csv of a feature run with the integer label column `y`."""
    samples = pd.read_csv(run_dir / "samples.csv", low_memory=False)
    samples["y"] = samples["label"].map(class_index).astype(int)
    return samples


def load_features(run_dir: Path, backbone: str) -> np.ndarray:
    return np.load(run_dir / "features" / f"{backbone}.npy")


def design_matrix(
    samples: pd.DataFrame, image: np.ndarray | None, fields: tuple[str, ...]
) -> pd.DataFrame:
    """Image feature columns img_0..img_{d-1} followed by the clinical fields."""
    parts = []
    if image is not None:
        columns = [f"img_{i}" for i in range(image.shape[1])]
        parts.append(pd.DataFrame(image, columns=columns, index=samples.index))
    if fields:
        parts.append(samples[list(fields)])
    if not parts:
        raise ValueError("A design matrix needs image features or clinical fields.")
    return pd.concat(parts, axis=1)


def make_preprocessor(
    columns: pd.Index, pca_dim: int | None, fields: tuple[str, ...], seed: int
) -> ColumnTransformer:
    """Scale and PCA-reduce the image block; impute, scale and encode the clinical block.

    Everything is fitted on the training rows only, as part of the model pipeline.
    """
    transformers = []
    image_columns = [c for c in columns if c.startswith("img_")]
    if image_columns:
        steps = [("scale", StandardScaler())]
        if pca_dim is not None:
            steps.append(("pca", PCA(n_components=pca_dim, random_state=seed)))
        transformers.append(("image", Pipeline(steps), image_columns))
    numeric = [f for f in fields if f == "age"]
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if "site" in fields:
        transformers.append(
            (
                "site",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                        (
                            "onehot",
                            OneHotEncoder(
                                categories=[[*SITE_GROUPS, "missing"]],
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                ["site"],
            )
        )
    binary = [f for f in fields if f in SYMPTOM_FIELDS]
    if binary:
        transformers.append(
            (
                "symptoms",
                # No missing-value indicator: UNK in grew and changed is far more common for
                # BCC and SCC than for ACK, so the indicator would leak the label.
                SimpleImputer(strategy="most_frequent"),
                binary,
            )
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
