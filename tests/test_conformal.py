import math

import numpy as np

from skinshift.evaluation.conformal import (
    conformal_quantile,
    label_scores,
    mondrian_quantiles,
    prediction_sets,
    set_metrics,
    true_label_scores,
)


def test_quantile_rank():
    scores = np.arange(1, 20) / 20  # n = 19
    # ceil(20 * 0.9) = 18 -> 18th smallest
    assert conformal_quantile(scores, 0.1) == scores[17]
    assert conformal_quantile(np.array([0.1, 0.2]), 0.1) == math.inf


def test_coverage_holds_on_exchangeable_data():
    rng = np.random.default_rng(0)
    covered = []
    for _ in range(200):
        logits = rng.normal(size=(400, 5))
        proba = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y = np.array([rng.choice(5, p=p) for p in proba])
        q = conformal_quantile(true_label_scores(proba[:200], y[:200], "lac"), 0.1)
        sets = prediction_sets(proba[200:], q, "lac")
        covered.append(set_metrics(sets, y[200:])["coverage"])
    assert np.mean(covered) >= 0.89


def test_aps_score_and_mondrian():
    proba = np.array([[0.5, 0.3, 0.2]])
    assert np.allclose(label_scores(proba, "aps"), [[0.5, 0.8, 1.0]])
    q = mondrian_quantiles(np.array([0.1, 0.2]), np.array([0, 1]), 0.1, 3)
    assert np.isinf(q).all()  # one sample per class is too few
