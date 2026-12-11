"""Fast correctness checks for the Phase 2 extensions (run: pytest tests/test_phase2.py)."""

import numpy as np
import pytest

from phase2.common import (
    Phase1GB, Phase1RF, corrected_ttest, cv_splits, load_full_dataset, logistic_regression,
)
from phase2.feature_selection import RFESelected, rfe_path
from phase2.mlp import MLPClassifier, _Net
from phase2.stacking import StackingEnsemble


@pytest.fixture(scope="module")
def data():
    X, y, names = load_full_dataset()
    return X, y, names


def test_full_dataset_used_without_grades(data):
    X, y, names = data
    assert X.shape[0] == 395, "Phase 2 must use the full dataset"
    assert not {"G1", "G2", "G3", "at_risk"} & set(names)
    assert set(np.unique(y)) == {0, 1}


def test_cv_folds_are_disjoint_and_stratified(data):
    _, y, _ = data
    splits = cv_splits(y)
    assert len(splits) == 25
    for tr, te in splits:
        assert not set(tr) & set(te)
        assert abs(y[te].mean() - y.mean()) < 0.03


def test_mlp_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    net = _Net((5, 4, 3, 1), rng)
    X = rng.random((7, 5))
    y = rng.integers(0, 2, 7).astype(float)
    w = rng.random(7) + 0.5
    l2 = 0.01
    p, cache = net.forward(X)
    gW, gb = net.backward(p, y, w, cache, l2)
    h = 1e-6
    for l in range(len(net.W)):
        for idx in np.ndindex(net.W[l].shape):
            orig = net.W[l][idx]
            net.W[l][idx] = orig + h
            lp = net.loss(net.forward(X)[0], y, w, l2)
            net.W[l][idx] = orig - h
            lm = net.loss(net.forward(X)[0], y, w, l2)
            net.W[l][idx] = orig
            assert abs((lp - lm) / (2 * h) - gW[l][idx]) < 1e-6
        for i in range(len(net.b[l])):
            orig = net.b[l][i]
            net.b[l][i] = orig + h
            lp = net.loss(net.forward(X)[0], y, w, l2)
            net.b[l][i] = orig - h
            lm = net.loss(net.forward(X)[0], y, w, l2)
            net.b[l][i] = orig
            assert abs((lp - lm) / (2 * h) - gb[l][i]) < 1e-6


def test_mlp_learns_a_nonlinear_rule():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, size=(400, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)  # XOR-like quadrants
    m = MLPClassifier(hidden=(16, 8), dropout=0.0, l2=0.0, n_ensemble=1, max_epochs=300).fit(X, y)
    assert (m.predict(X) == y).mean() > 0.9
    p = m.predict_proba(X)
    assert p.shape == (400, 2) and np.allclose(p.sum(axis=1), 1)


def test_rfe_path_is_nested(data):
    X, y, _ = data
    path = rfe_path(X[:200], y[:200], k_grid=(5, 10, 20))
    assert [len(path[k]) for k in (5, 10, 20)] == [5, 10, 20]
    assert set(path[5]) <= set(path[10]) <= set(path[20]) <= set(path[X.shape[1]])


def test_rfe_selected_uses_only_training_data(data):
    X, y, _ = data
    tr, te = cv_splits(y)[0]
    m = RFESelected(logistic_regression).fit(X[tr], y[tr])
    assert m.k_ in m.inner_scores_ and len(m.selected_) == m.k_
    # Changing the test rows must not change what was selected.
    X2 = X.copy()
    X2[te] = np.random.default_rng(0).random((len(te), X.shape[1]))
    m2 = RFESelected(logistic_regression).fit(X2[tr], y[tr])
    assert np.array_equal(m.selected_, m2.selected_)


def test_stacking_structure(data):
    X, y, _ = data
    tr, te = cv_splits(y)[0]
    base = [("GB", Phase1GB, False), ("RF", lambda: Phase1RF(n_estimators=10), True),
            ("LR", logistic_regression, True)]
    st = StackingEnsemble(base).fit(X[tr], y[tr])
    assert st.oof_.shape == (len(tr), 3)          # out-of-fold base predictions
    assert set(st.meta_weights_) == {"GB", "RF", "LR"}
    assert len(st.models_) == 3                   # base models refit on the full fold
    p = st.predict_proba(X[te])
    assert p.shape == (len(te), 2) and np.all((p >= 0) & (p <= 1))


def test_corrected_ttest_is_more_conservative_than_naive():
    rng = np.random.default_rng(0)
    a = 0.70 + 0.03 * rng.standard_normal(25)
    b = a - 0.01 + 0.01 * rng.standard_normal(25)
    _, t_corr, p_corr = corrected_ttest(a, b, n_train=316, n_test=79)
    d = a - b
    t_naive = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    assert abs(t_corr) < abs(t_naive) and 0 <= p_corr <= 1
