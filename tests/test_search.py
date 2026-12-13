import numpy as np
import pandas as pd

from skinshift.models.search import FitContext, Task, fit_predict, prepare, sample_trials


def test_trials_depend_only_on_classifier_and_seed():
    a = sample_trials("svm", 5, [16, 32], 2026)
    b = sample_trials("svm", 5, [16, 32], 2026)
    c = sample_trials("lr", 5, [16, 32], 2026)
    assert a == b and a != c
    assert all(t["pca_dim"] in (16, 32) for t in a)


def _data(n=120, d=20, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.array(["AK/SCC", "BCC", "BKL/SEK", "MEL", "NEV"])[np.arange(n) % 5]
    frame = pd.DataFrame(
        {
            "label": labels,
            "group": [f"g{i // 2}" for i in range(n)],
            "age": rng.uniform(20, 80, n),
            "site": "trunk",
        }
    )
    x = rng.normal(size=(n, d)) + (np.arange(n) % 5)[:, None]
    return frame, x


def test_pca_prefix_equals_smaller_pca():
    from sklearn.decomposition import PCA

    frame, x = _data()
    prep = prepare(Task("ham10000", "image"), frame, x, frame, x, max_dim=10)
    small = PCA(4, svd_solver="full").fit_transform(x)
    np.testing.assert_allclose(np.abs(prep.z_train[:, :4]), np.abs(small), atol=1e-6)


def test_fit_predict_returns_probabilities_for_all_classes():
    frame, x = _data()
    prep = prepare(Task("ham10000", "both"), frame, x, frame, x, max_dim=8)
    x_tr, x_ev = prep.matrices(8)
    ctx = FitContext()
    for name, params in (
        ("lr", {"C": 1.0}),
        ("svm", {"C": 1.0, "gamma": 0.1}),
        ("knn", {"n_neighbors": 5, "weights": "uniform", "metric": "cosine"}),
        (
            "xgboost",
            {
                "learning_rate": 0.1,
                "max_depth": 3,
                "min_child_weight": 1,
                "subsample": 1,
                "colsample_bytree": 1,
                "reg_lambda": 1,
            },
        ),
    ):
        proba, _ = fit_predict(name, params, x_tr, prep.y_train, prep.groups_train, x_ev, ctx, True)
        assert proba.shape == (len(x_ev), 5)
        np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-5)
        assert (proba.argmax(axis=1) == prep.y_train).mean() > 0.5
