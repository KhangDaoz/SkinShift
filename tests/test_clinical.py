import numpy as np
import pandas as pd

from skinshift.features.clinical import ClinicalEncoder


def _frame(ages, symptoms):
    return pd.DataFrame(
        {
            "age": ages,
            "location": ["trunk"] * len(ages),
            **{s: symptoms for s in ("itch", "grew", "hurt", "changed", "bleed", "elevation")},
        }
    )


def test_encoder_imputes_with_train_statistics_only():
    train = _frame([20.0, 30.0, np.nan], [1.0, 1.0, np.nan])
    test = _frame([np.nan, 90.0], [np.nan, 0.0])
    encoder = ClinicalEncoder("pad").fit(train)
    out = encoder.transform(test)
    names = encoder.names
    assert out[0, names.index("age")] == 25.0  # train median, not influenced by test's 90
    assert out[0, names.index("age_missing")] == 1.0
    assert out[0, names.index("itch")] == 1.0  # train mode
    # Refitting on train after seeing test changes nothing.
    assert ClinicalEncoder("pad").fit(train).age_median_ == encoder.age_median_


def test_common_fields_have_no_symptoms():
    encoder = ClinicalEncoder("common").fit(_frame([40.0], [1.0]))
    assert "itch" not in encoder.names
    assert encoder.transform(_frame([np.nan], [0.0])).shape == (1, len(encoder.names))


def test_unknown_location_raises():
    encoder = ClinicalEncoder("common").fit(_frame([40.0], [1.0]))
    bad = _frame([40.0], [1.0]).assign(location=["moon"])
    try:
        encoder.transform(bad)
    except ValueError:
        return
    raise AssertionError("unknown location accepted")
