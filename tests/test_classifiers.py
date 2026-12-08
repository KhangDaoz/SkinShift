import numpy as np

from skinshift.evaluation.metrics import classification_metrics
from skinshift.models.classifiers import fit_classifier, make_classifier, predict_proba


def test_calibrated_svm_keeps_class_balance_of_the_selected_svm():
    rng = np.random.default_rng(0)
    counts = [400, 60, 60, 30, 30]
    y = np.concatenate([np.full(n, k) for k, n in enumerate(counts)])
    x = rng.normal(size=(len(y), 6)) + np.eye(5, 6)[y] * 1.2
    plain = fit_classifier(make_classifier("svm", {"C": 1.0}, 0, probability=False), x, y)
    calibrated = fit_classifier(make_classifier("svm", {"C": 1.0}, 0, probability=True), x, y)
    ba_plain = classification_metrics(y, plain.predict(x))["balanced_accuracy"]
    ba_calibrated = classification_metrics(y, predict_proba(calibrated, x).argmax(1))[
        "balanced_accuracy"
    ]
    assert abs(ba_plain - ba_calibrated) < 0.08
