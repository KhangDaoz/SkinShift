import numpy as np
import pandas as pd

from skinshift.data.splits import assign_splits
from skinshift.features.clinical import ClinicalEncoder


def _frame(n_groups=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        label = ["AK/SCC", "BCC", "BKL/SEK", "MEL", "NEV"][g % 5]
        for _ in range(rng.integers(1, 4)):
            rows.append({"group": f"g{g}", "label": label})
    return pd.DataFrame(rows)


def test_assign_splits_keeps_groups_together_and_matches_ratio():
    frame = _frame()
    parts = assign_splits(frame, {"train": 14, "val": 3, "test": 3}, seed=2026)
    frame["split"] = parts
    assert frame.groupby("group")["split"].nunique().max() == 1
    share = frame["split"].value_counts(normalize=True)
    assert abs(share["train"] - 0.7) < 0.06
    again = assign_splits(frame, {"train": 14, "val": 3, "test": 3}, seed=2026)
    assert (again == parts).all()


def test_clinical_encoder_fits_on_train_only():
    train = pd.DataFrame(
        {
            "age": [20.0, np.nan, 40.0],
            "site": ["trunk", "missing", "trunk"],
            "itch": [1, np.nan, 1],
            "grew": [0, 0, 1],
            "hurt": [0, 0, 0],
            "changed": [np.nan, 0, 0],
            "bleed": [0, 1, 1],
            "elevation": [1, 1, 0],
        }
    )
    test = train.assign(age=[np.nan, 90.0, 10.0], itch=[np.nan, 0, 0])
    enc = ClinicalEncoder("pad").fit(train)
    X = enc.transform(test)
    assert X.shape == (3, len(enc.columns))
    col = enc.columns.index
    assert X[0, col("age")] == 30.0 and X[0, col("age_missing")] == 1.0
    assert X[0, col("itch")] == 1.0  # train mode, not test values
    assert X[1, col("site_missing")] == 1.0
    assert ClinicalEncoder("common").fit(train).transform(test).shape[1] == 8
