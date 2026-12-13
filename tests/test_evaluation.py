import math

import numpy as np

from skinshift.evaluation import conformal
from skinshift.evaluation.metrics import bootstrap_metrics, point_metrics
from skinshift.evaluation.prior import adjust, class_prior


def test_point_metrics_balanced_accuracy_ignores_absent_classes():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    m = point_metrics(y, pred)
    assert math.isclose(m["balanced_accuracy"], (0.5 + 1.0) / 2)
    assert math.isnan(m["recall/MEL"])
    assert math.isclose(m["accuracy"], 0.75)


def test_bootstrap_contrast_of_identical_models_is_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 200)
    pred = np.where(rng.random(200) < 0.7, y, rng.integers(0, 5, 200))
    groups = np.repeat(np.arange(50), 4)
    out = bootstrap_metrics(
        y, {"a": pred, "b": pred.copy()}, groups, n_boot=50, contrasts={"d": {"a": 1, "b": -1}}
    )
    d = out["contrasts"]["d"]["balanced_accuracy"]
    assert d["value"] == 0 and d["ci_low"] == 0 and d["ci_high"] == 0
    a = out["models"]["a"]["balanced_accuracy"]
    assert a["ci_low"] <= a["value"] <= a["ci_high"]
    assert out["n_groups"] == 50


def test_quantile_rank_and_infinite_threshold():
    values = np.arange(1, 10, dtype=float)  # n = 9
    assert conformal.quantile(values, 0.1) == 9.0  # ceil(10 * 0.9) = 9
    assert conformal.quantile(values, 0.5) == 5.0
    assert conformal.quantile(np.array([0.3]), 0.1) == math.inf


def test_aps_score_of_top_label_is_its_probability():
    p = np.array([[0.6, 0.3, 0.1]])
    s = conformal.scores(p, "aps")
    np.testing.assert_allclose(s, [[0.6, 0.9, 1.0]])
    np.testing.assert_allclose(conformal.scores(p, "lac"), [[0.4, 0.7, 0.9]])


def test_split_conformal_reaches_target_coverage_on_exchangeable_data():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(4000, 5))
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(5, p=p) for p in proba])
    for kind in ("lac", "aps"):
        th = conformal.calibrate(proba[:2000], y[:2000], 0.1, kind)
        sets = conformal.predict_sets(proba[2000:], th, kind)
        cov = conformal.evaluate_sets(sets, y[2000:], tuple("abcde"))["coverage"]
        assert 0.87 <= cov <= 0.93


def test_mondrian_gives_infinite_threshold_to_rare_class():
    proba = np.full((20, 3), 1 / 3)
    y = np.array([0] * 10 + [1] * 9 + [2])
    th = conformal.calibrate(proba, y, 0.1, "lac", mondrian=True)
    assert math.isinf(th[2]) and np.isfinite(th[0])


def test_prior_adjustment_recovers_target_prior_for_flat_proba():
    proba = np.full((3, 2), 0.5)
    out = adjust(proba, np.array([0.5, 0.5]), np.array([0.8, 0.2]))
    np.testing.assert_allclose(out, [[0.8, 0.2]] * 3)
    np.testing.assert_allclose(class_prior(np.array([0, 0, 1]), 3, 1.0), [3 / 6, 2 / 6, 1 / 6])
