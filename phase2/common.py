"""
Shared Phase 2 infrastructure: data, model wrappers, and the evaluation protocol.

Every model here exposes the same small interface:
    fit(X, y) -> self          X: 2-D numpy array, y: 0/1 numpy array
    predict_proba(X) -> (n, 2) array of class probabilities
    predict(X) -> 0/1 labels (threshold 0.5 on P(at_risk))
so that the evaluation, feature-selection and stacking code can treat the
Phase 1 models, sklearn models and the scratch neural network identically.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold

from student_project import RandomForest, load_data, preprocess_data, train_gb_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
FULL_DATA = REPO_ROOT / "datasets" / "student-mat.csv"
SEED = 42

# 5-fold CV repeated 5 times = 25 paired train/test evaluations per model.
N_SPLITS = 5
N_REPEATS = 5


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_full_dataset():
    """
    Full UCI dataset (395 students), run through the Phase 1 preprocess_data().

    Returns (X, y, feature_names). G1/G2/G3 are excluded (no leakage).
    preprocess_data min-max scales with dataset-wide min/max; that is an affine
    map, so any model that re-fits its own scaler on the training fold (all of
    ours that are scale-sensitive do) ends up with exactly the transform it
    would have learned from raw training data, and the tree models are
    invariant to monotone rescaling. Hence no validation information leaks.
    """
    proc = preprocess_data(load_data(FULL_DATA))
    X = proc.drop(columns=["at_risk"])
    y = proc["at_risk"].to_numpy().astype(int)
    return X.to_numpy(dtype=float), y, list(X.columns)


# ---------------------------------------------------------------------------
# Model wrappers
# ---------------------------------------------------------------------------
class ProbaModel:
    """Base class: default predict() thresholds predict_proba at 0.5."""

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class Phase1GB(ProbaModel):
    """Phase 1 gradient boosting pipeline (train_gb_pipeline), unchanged."""

    name = "GB (Phase 1)"

    def fit(self, X, y):
        self.model_ = train_gb_pipeline(pd.DataFrame(X), pd.Series(y))
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(pd.DataFrame(X))


class Phase1RF(ProbaModel):
    """Phase 1 from-scratch RandomForest, with a fixed Phase 2 configuration."""

    name = "RF (Phase 1, scratch)"

    def __init__(self, n_estimators=100, max_depth=6, random_state=SEED):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = RandomForest(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
        ).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        # Use the forest's own majority vote, as in Phase 1.
        return self.model_.predict(X)


class SklearnModel(ProbaModel):
    """Wrap any sklearn classifier factory in the common interface."""

    def __init__(self, factory, name):
        self.factory = factory
        self.name = name

    def fit(self, X, y):
        self.model_ = self.factory().fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def logistic_regression(C=1.0):
    """Min-max scaled, class-balanced L2 logistic regression."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler

    return SklearnModel(
        lambda: make_pipeline(
            MinMaxScaler(),
            LogisticRegression(C=C, class_weight="balanced", max_iter=5000),
        ),
        "Logistic regression",
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def cv_splits(y, n_splits=N_SPLITS, n_repeats=N_REPEATS, seed=SEED):
    """The fixed list of (train_idx, test_idx) folds shared by every experiment."""
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return list(rskf.split(np.zeros(len(y)), y))


def score(y_true, proba, pred):
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "f1": f1_score(y_true, pred, zero_division=0),
        "bal_acc": balanced_accuracy_score(y_true, pred),
    }


def evaluate(make_model, X, y, splits, label=None, verbose=True):
    """
    Fit a fresh model on every training fold and score it on the test fold.
    Returns a DataFrame with one row per fold. All fitting (scalers, feature
    selection, stacking meta-learners...) happens inside make_model().fit, so
    test folds are never seen during training.
    """
    rows = []
    for k, (tr, te) in enumerate(splits):
        model = make_model()
        model.fit(X[tr], y[tr])
        proba = model.predict_proba(X[te])[:, 1]
        pred = model.predict(X[te])
        rows.append({"fold": k, **score(y[te], proba, pred)})
    df = pd.DataFrame(rows)
    if verbose:
        name = label or getattr(make_model(), "name", "model")
        m = df.mean(numeric_only=True)
        print(f"  {name:<40} AUC={m.roc_auc:.3f} PR-AUC={m.pr_auc:.3f} "
              f"F1={m.f1:.3f} BalAcc={m.bal_acc:.3f}", flush=True)
    return df


def corrected_ttest(a, b, n_train, n_test):
    """
    Corrected repeated k-fold paired t-test (Nadeau & Bengio 2003;
    Bouckaert & Frank 2004). CV folds share training data, so the naive
    t-test underestimates variance; the correction inflates it by n_test/n_train.
    Returns (mean difference a-b, t statistic, two-sided p-value).
    """
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), float("inf") if d.mean() else 0.0, 0.0 if d.mean() else 1.0
    t = d.mean() / np.sqrt((1.0 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(d.mean()), float(t), float(p)


def compare(results_a, results_b, splits, metric="roc_auc"):
    """Paired comparison of two per-fold result tables on one metric."""
    n_test = np.mean([len(te) for _, te in splits])
    n_train = np.mean([len(tr) for tr, _ in splits])
    a, b = results_a[metric].to_numpy(), results_b[metric].to_numpy()
    diff, t, p = corrected_ttest(a, b, n_train, n_test)
    return {"metric": metric, "diff": diff, "wins": int((a > b).sum()),
            "ties": int((a == b).sum()), "folds": len(a), "p_corrected": p}


def summarize(results):
    """{name: per-fold DataFrame} -> table of mean (std) per metric."""
    rows = []
    for name, df in results.items():
        row = {"model": name}
        for m in ["roc_auc", "pr_auc", "f1", "bal_acc"]:
            row[m] = df[m].mean()
            row[m + "_std"] = df[m].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)
