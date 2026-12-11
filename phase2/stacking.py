"""
Extension 2: stacking (AIMA 4e, 19.8.3), implemented from scratch.

Level-0 (base) models: the Phase 1 gradient boosting pipeline, the Phase 1
from-scratch random forest, plus logistic regression (and optionally the
scratch MLP). Level-1 (meta) model: logistic regression on the base models'
predicted probabilities.

To train the meta-learner on predictions the base models did NOT see during
their own training, we use internal cross-validation on the training fold:

    for each inner fold j = 1..J:
        fit every base model on the other J-1 parts
        predict P(at_risk) for part j            -> out-of-fold matrix Z (n x m)
    fit the meta-learner on (Z, y)
    refit every base model on the whole training fold

At prediction time the refit base models produce z(x), and the meta-learner
outputs P(at_risk | z(x)). Its coefficients show how much each base model is
trusted. Optionally a feature-selection step (GB-importance RFE, k chosen by
inner CV) runs first; each base model can then use the selected subset or all
features.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .common import SEED, ProbaModel, logistic_regression
from .feature_selection import RFESelected


def _logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


class StackingEnsemble(ProbaModel):
    """
    base: list of (name, factory, use_selected) tuples. factory() returns a
    fresh model with fit/predict_proba; use_selected says whether that model
    sees only the RFE-selected features (needs select_features=True).
    """

    def __init__(self, base, n_inner=5, meta_C=0.1, meta_input="proba", select_features=False,
                 name="Stacking"):
        self.base = base
        self.n_inner = n_inner
        self.meta_C = meta_C
        self.meta_input = meta_input  # "proba" or "logit" of the base probabilities
        self.select_features = select_features
        self.name = name

    def _cols(self, use_selected, n_features):
        return self.selected_ if (use_selected and self.select_features) else np.arange(n_features)

    def _base_matrix(self, models, X):
        cols = [m.predict_proba(X[:, c])[:, 1] for (m, c) in models]
        return np.column_stack(cols)

    def _meta_features(self, Z):
        return _logit(Z) if self.meta_input == "logit" else Z

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        n, d = X.shape

        if self.select_features:
            # Feature subset chosen on the training fold only (k by inner CV, LR scorer).
            sel = RFESelected(logistic_regression).fit(X, y)
            self.selected_, self.k_ = sel.selected_, sel.k_

        # 1) Out-of-fold base predictions for the meta-learner.
        Z = np.zeros((n, len(self.base)))
        inner = StratifiedKFold(self.n_inner, shuffle=True, random_state=SEED)
        for tr, va in inner.split(X, y):
            for j, (_, factory, use_sel) in enumerate(self.base):
                c = self._cols(use_sel, d)
                m = factory().fit(X[tr][:, c], y[tr])
                Z[va, j] = m.predict_proba(X[va][:, c])[:, 1]
        self.oof_ = Z

        # 2) Meta-learner on the out-of-fold probabilities. Class-balanced so its
        #    0.5 threshold suits the ~1:2 class ratio; mild L2 (C=0.1) because the
        #    base predictions are strongly correlated.
        self.meta_ = LogisticRegression(C=self.meta_C, class_weight="balanced", max_iter=5000)
        self.meta_.fit(self._meta_features(Z), y)

        # 3) Refit every base model on the full training fold.
        self.models_ = []
        for _, factory, use_sel in self.base:
            c = self._cols(use_sel, d)
            self.models_.append((factory().fit(X[:, c], y), c))
        return self

    @property
    def meta_weights_(self):
        return dict(zip([b[0] for b in self.base], self.meta_.coef_[0]))

    def predict_proba(self, X):
        Z = self._base_matrix(self.models_, np.asarray(X, dtype=float))
        return self.meta_.predict_proba(self._meta_features(Z))


class SoftVoting(ProbaModel):
    """Unweighted average of base probabilities: the no-meta-learner baseline for stacking."""

    def __init__(self, base, name="Soft voting"):
        self.base, self.name = base, name

    def fit(self, X, y):
        self.models_ = [factory().fit(X, y) for _, factory, _ in self.base]
        return self

    def predict_proba(self, X):
        p1 = np.mean([m.predict_proba(X)[:, 1] for m in self.models_], axis=0)
        return np.column_stack([1 - p1, p1])
