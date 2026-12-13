from skinshift.models.classifiers import sample_trials


def test_sample_trials_reproducible_and_per_classifier():
    a = sample_trials("svm", 30, [16, 32, 64], seed=2026)
    b = sample_trials("svm", 30, [16, 32, 64], seed=2026)
    assert a == b
    assert len(a) == 30 and {t["pca_dim"] for t in a} <= {16, 32, 64}
    assert sample_trials("lr", 5, [16], 2026) != sample_trials("lr", 5, [16], 2027)
    for t in sample_trials("xgboost", 30, [16], 2026):
        assert 0.01 <= t["params"]["learning_rate"] <= 0.3
        assert 3 <= t["params"]["max_depth"] <= 10
