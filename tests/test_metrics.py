import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from skinshift.evaluation.metrics import classification_metrics, compare, evaluate
from skinshift.evaluation.prior import adjust


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 5, 300), rng.integers(0, 5, 300)
    m = classification_metrics(y, p)
    assert np.isclose(m["balanced_accuracy"], balanced_accuracy_score(y, p))
    assert np.isclose(m["macro_f1"], f1_score(y, p, average="macro"))


def test_bootstrap_ci_contains_point_and_is_reproducible():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 200)
    p = np.where(rng.random(200) < 0.7, y, rng.integers(0, 5, 200))
    groups = np.repeat(np.arange(100), 2)
    a = evaluate(y, p, groups, 200, seed=3)["balanced_accuracy"]
    b = evaluate(y, p, groups, 200, seed=3)["balanced_accuracy"]
    assert a == b
    assert a["ci_low"] <= a["value"] <= a["ci_high"]
    d = compare(y, p, p, groups, 50, seed=3)["balanced_accuracy"]
    assert d["value"] == d["ci_low"] == d["ci_high"] == 0


def test_prior_adjustment_identity_and_normalisation():
    proba = np.array([[0.2, 0.8], [0.6, 0.4]])
    assert np.allclose(adjust(proba, [0.5, 0.5], [0.5, 0.5]), proba)
    out = adjust(proba, [0.5, 0.5], [0.9, 0.1])
    assert np.allclose(out.sum(1), 1) and out[0, 0] > proba[0, 0]
