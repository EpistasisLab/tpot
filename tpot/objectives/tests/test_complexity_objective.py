import numpy as np
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.neural_network import MLPClassifier

from tpot.objectives.complexity import calculate_model_complexity


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


def test_mlp_complexity_counts_all_weights():
    X, y = _data()
    mlp = MLPClassifier(hidden_layer_sizes=(7,), max_iter=50, random_state=0).fit(X, y)
    expected = sum(coef.size + intercept.size for coef, intercept in zip(mlp.coefs_, mlp.intercepts_))
    # (5, 7) and (7, 1) weight matrices: 35 + 7 + 7 + 1 = 50 parameters,
    # not len(coefs_[0]) + len(coefs_[1]) + intercepts = 20.
    assert expected == 50
    assert calculate_model_complexity(mlp) == expected


def test_naive_bayes_complexity_counts_all_coefficients():
    X, y = _data()
    X = np.abs(X)

    gaussian = GaussianNB().fit(X, y)
    expected = gaussian.class_prior_.size + gaussian.theta_.size + gaussian.var_.size
    assert expected == 22
    assert calculate_model_complexity(gaussian) == expected

    for cls in (BernoulliNB, MultinomialNB):
        model = cls().fit(X, y)
        expected = model.class_log_prior_.size + model.feature_log_prob_.size
        assert expected == 12
        assert calculate_model_complexity(model) == expected
