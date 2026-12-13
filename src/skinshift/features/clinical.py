"""Clinical feature encoder fitted on the train split only (ADR 0003)."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from skinshift.data.common import LOCATION_GROUPS, SYMPTOMS

FIELD_SETS = {"common": ("age", "location"), "pad": ("age", "location", *SYMPTOMS)}
RAW_COLUMNS = ["age", "location", *SYMPTOMS]


class ClinicalEncoder(TransformerMixin, BaseEstimator):
    """Age (median-imputed, with a missing flag), one-hot location, mode-imputed symptoms."""

    def __init__(self, fields: str = "common") -> None:
        self.fields = fields

    def fit(self, frame: pd.DataFrame, y=None) -> "ClinicalEncoder":
        if self.fields not in FIELD_SETS:
            raise ValueError(
                f"Unknown clinical field set {self.fields!r}; use {sorted(FIELD_SETS)}"
            )
        self.symptom_modes_: dict[str, float] = {}
        age = frame["age"].astype(float)
        if age.notna().sum() == 0:
            raise ValueError("Cannot fit the age imputer: no age in the train split")
        self.age_median_ = float(age.median())
        if self.fields == "pad":
            for symptom in SYMPTOMS:
                modes = frame[symptom].dropna().mode()
                self.symptom_modes_[symptom] = float(modes.min()) if len(modes) else 0.0
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.names, dtype=object)

    @property
    def names(self) -> list[str]:
        names = ["age", "age_missing", *(f"location_{g}" for g in LOCATION_GROUPS)]
        if self.fields == "pad":
            names += list(SYMPTOMS)
        return names

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "age_median_"):
            raise RuntimeError("ClinicalEncoder.transform called before fit")
        age = frame["age"].astype(float)
        columns = [age.fillna(self.age_median_).to_numpy(), age.isna().to_numpy(float)]
        location = frame["location"].to_numpy()
        unknown = set(location) - set(LOCATION_GROUPS)
        if unknown:
            raise ValueError(f"Unknown location groups: {sorted(unknown)}")
        columns += [(location == g).astype(float) for g in LOCATION_GROUPS]
        if self.fields == "pad":
            for symptom in SYMPTOMS:
                columns.append(frame[symptom].astype(float).fillna(self.symptom_modes_[symptom]))
        return np.column_stack(columns).astype(np.float32)
