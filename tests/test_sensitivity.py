import numpy as np
import pandas as pd

from skinshift.evaluation.sensitivity import contrast, weights


def test_weights_resample_whole_groups():
    frame = pd.DataFrame({"group": ["a", "a", "b", "c"]})
    w = weights(frame, {"n_bootstrap": 30}, 2026)
    assert w.shape == (31, 4)
    np.testing.assert_array_equal(w[0], np.ones(4))
    np.testing.assert_array_equal(w[:, 0], w[:, 1])
    assert (w[:, 1:].sum(axis=1) == 3).all()


def test_contrast_keeps_draws_paired():
    shared = np.array([0.5, 0.25, 0.75])
    a = {"a": shared + 0.125, "b": shared}
    b = {"a": np.zeros(3), "b": np.zeros(3)}
    result = contrast(a, b, ("target", "source", "drop"))
    pair = result["pairs"]["a - b"]
    assert pair["ci_low"] == pair["value"] == pair["ci_high"] == 0.125
