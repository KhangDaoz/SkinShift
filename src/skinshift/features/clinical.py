"""Clinical feature matrix with train-fitted imputation (ADR 0003)."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from skinshift.data.common import MISSING_SITE, SITE_GROUPS, SYMPTOMS

FIELD_SETS = {"common": (), "pad": SYMPTOMS}


@dataclass
class ClinicalEncoder:
    """Age with missing flag, one-hot site, and (for `pad`) six symptoms.

    `fit` learns the age median and symptom modes on train only.
    """

    fields: str = "common"
    age_median: float = field(default=float("nan"), init=False)
    symptom_modes: dict[str, float] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.fields not in FIELD_SETS:
            raise ValueError(f"Unknown clinical field set {self.fields!r}.")

    @property
    def columns(self) -> list[str]:
        sites = [f"site_{s}" for s in (*SITE_GROUPS, MISSING_SITE)]
        return ["age", "age_missing", *sites, *FIELD_SETS[self.fields]]

    def fit(self, frame: pd.DataFrame) -> "ClinicalEncoder":
        age = frame["age"].astype(float)
        self.age_median = float(age.median()) if age.notna().any() else 0.0
        for name in FIELD_SETS[self.fields]:
            mode = frame[name].dropna().mode()
            self.symptom_modes[name] = float(mode.iloc[0]) if len(mode) else 0.0
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if np.isnan(self.age_median):
            raise RuntimeError("Call fit before transform.")
        age = frame["age"].astype(float)
        cols = [age.fillna(self.age_median).to_numpy(), age.isna().to_numpy(dtype=float)]
        for site in (*SITE_GROUPS, MISSING_SITE):
            cols.append((frame["site"] == site).to_numpy(dtype=float))
        for name in FIELD_SETS[self.fields]:
            cols.append(frame[name].astype(float).fillna(self.symptom_modes[name]).to_numpy())
        return np.column_stack(cols).astype(np.float32)
