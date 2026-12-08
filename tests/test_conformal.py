import numpy as np
import pytest

from skinshift.evaluation.conformal import calibrate, class_coverage, predict_sets, set_statistics
from skinshift.evaluation.prior_shift import adjust_to_prior, class_prior


def _toy(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, 5)) * 2
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    labels = np.array([rng.choice(5, p=p) for p in probs])
    return probs, labels


@pytest.mark.parametrize("score", ["lac", "aps"])
@pytest.mark.parametrize("mondrian", [False, True])
def test_coverage_holds_on_exchangeable_data(score, mondrian):
    cal_probs, cal_labels = _toy(3000, 0)
    test_probs, test_labels = _toy(3000, 1)
    thresholds = calibrate(cal_probs, cal_labels, alpha=0.1, score=score, mondrian=mondrian)
    sets = predict_sets(test_probs, thresholds, score)
    stats = set_statistics(sets, test_labels)
    assert stats["coverage"] >= 0.88
    if mondrian:
        assert np.nanmin(class_coverage(sets, test_labels, 5)) >= 0.85


def test_aps_set_contains_top_label_when_threshold_is_reached():
    probs = np.array([[0.6, 0.3, 0.1]])
    sets = predict_sets(probs, np.full(3, 0.9), "aps")
    assert sets.tolist() == [[True, True, False]]


def test_prior_adjustment_shifts_mass_toward_target_prior():
    probs = np.array([[0.5, 0.5]])
    adjusted = adjust_to_prior(probs, np.array([0.5, 0.5]), np.array([0.8, 0.2]))
    assert np.allclose(adjusted, [[0.8, 0.2]])
    assert np.allclose(class_prior(np.array([0, 0, 1]), 3, smoothing=0), [2 / 3, 1 / 3, 0])
