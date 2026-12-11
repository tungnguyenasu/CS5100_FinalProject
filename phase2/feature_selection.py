"""
Extension 1: dimensionality reduction by feature selection.

Method: Recursive Feature Elimination (RFE) driven by the Phase 1 gradient
boosting model's impurity-based feature importances, with the number of kept
features k chosen by an inner cross-validation on the training fold only
(i.e. nested CV, so the reported test scores are not biased by choosing k).

    1. Fit the Phase 1 GB pipeline on the current feature subset.
    2. Drop the least important ~20% of features (never stepping past the next
       candidate size in K_GRID), and repeat until the smallest size.
    3. This gives a nested sequence of subsets S_56 > S_30 > ... > S_5.
    4. For each candidate size, score the downstream model with inner 5-fold CV
       (ROC-AUC); keep the best size (ties -> fewer features), then rerun RFE
       on the whole training fold and fit the downstream model on S_k.

Univariate filters (ANOVA F-score, mutual information) were also tried; they
judge each feature in isolation and reduced ROC-AUC for every model, which is
why the model-based RFE is used (see run_experiments.py, "fs_filters").
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from student_project import train_gb_pipeline
from .common import SEED, ProbaModel

K_GRID = (5, 10, 15, 20, 30)


def gb_importances(X, y):
    """Impurity-based importances from the Phase 1 GB pipeline."""
    model = train_gb_pipeline(pd.DataFrame(X), pd.Series(y))
    imp = model.named_steps["classifier"].feature_importances_
    assert len(imp) == X.shape[1]  # all features numeric -> 1:1 with columns
    return imp


def rfe_path(X, y, k_grid=K_GRID, step=0.2):
    """
    Run GB-importance RFE and return {k: indices of the k kept features}
    for every k in k_grid, plus the full set.
    """
    n_features = X.shape[1]
    targets = sorted([k for k in k_grid if k < n_features], reverse=True)
    keep = np.arange(n_features)
    path = {n_features: keep.copy()}
    for k in targets:
        while len(keep) > k:
            imp = gb_importances(X[:, keep], y)
            n_drop = min(len(keep) - k, max(1, int(step * len(keep))))
            order = np.argsort(-imp, kind="mergesort")  # most important first
            keep = keep[order[: len(keep) - n_drop]]
        path[k] = np.sort(keep)
    return path


class RFESelected(ProbaModel):
    """
    Downstream model trained on an RFE-selected subset of features.

    k=None  -> choose k by inner CV (nested CV);  k=int -> fixed size.
    After fit: .selected_ (column indices), .k_ (chosen size),
    .inner_scores_ ({k: mean inner AUC}) when k was tuned.
    """

    def __init__(self, base_factory, k=None, k_grid=K_GRID, inner_splits=5, name=None):
        self.base_factory = base_factory
        self.k = k
        self.k_grid = k_grid
        self.inner_splits = inner_splits
        self.name = name or f"{base_factory().name} + RFE"

    def _choose_k(self, X, y):
        candidates = sorted(set([k for k in self.k_grid if k < X.shape[1]] + [X.shape[1]]))
        scores = {k: [] for k in candidates}
        inner = StratifiedKFold(self.inner_splits, shuffle=True, random_state=SEED)
        for tr, va in inner.split(X, y):
            path = rfe_path(X[tr], y[tr], self.k_grid)
            for k in candidates:
                idx = path[k]
                m = self.base_factory().fit(X[tr][:, idx], y[tr])
                scores[k].append(roc_auc_score(y[va], m.predict_proba(X[va][:, idx])[:, 1]))
        self.inner_scores_ = {k: float(np.mean(v)) for k, v in scores.items()}
        best = max(self.inner_scores_.values())
        # Smallest k whose inner score is within 0.001 of the best.
        return min(k for k, s in self.inner_scores_.items() if s >= best - 1e-3)

    def fit(self, X, y):
        self.k_ = self.k if self.k is not None else self._choose_k(X, y)
        self.selected_ = rfe_path(X, y, self.k_grid + (self.k_,))[min(self.k_, X.shape[1])]
        self.model_ = self.base_factory().fit(X[:, self.selected_], y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X[:, self.selected_])

    def predict(self, X):
        return self.model_.predict(X[:, self.selected_])


class FilterSelected(ProbaModel):
    """Univariate filter baseline: keep the top-k features by ANOVA F or mutual information."""

    def __init__(self, base_factory, k, method="anova"):
        self.base_factory, self.k, self.method = base_factory, k, method
        self.name = f"{base_factory().name} + {method} top-{k}"

    def fit(self, X, y):
        if self.method == "mi":
            s = mutual_info_classif(X, y, random_state=SEED)
        else:
            s = np.nan_to_num(f_classif(X, y)[0])
        self.selected_ = np.sort(np.argsort(-s, kind="mergesort")[: self.k])
        self.model_ = self.base_factory().fit(X[:, self.selected_], y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X[:, self.selected_])

    def predict(self, X):
        return self.model_.predict(X[:, self.selected_])
