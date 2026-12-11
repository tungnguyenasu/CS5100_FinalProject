# student_project/student_project.py
"""
CS4100/5100 Phase 1: Student Success Prediction.

Task: flag students at risk of failing, where ``at_risk = 1 if G3 < 10 else 0``.

Contents:
- Section A: data loading, EDA helpers, preprocessing
- Section B: Gradient Boosting pipeline (sklearn)
- Section C: Decision Tree + Random Forest implemented from scratch (numpy only)
- Section D: evaluation helper (F1 / ROC-AUC on a stratified validation split)

Importing this module is cheap: nothing is trained or loaded at import time.
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parents[1]
GRADE_COLS = ["G1", "G2", "G3"]
TARGET = "at_risk"
RANDOM_STATE = 42


# -------------------------
# Section A: Data Loading
# -------------------------
def _detect_separator(path):
    """Return ';' or ',' depending on which appears more in the header line."""
    with open(path, "r", encoding="utf-8") as fh:
        header = fh.readline()
    return ";" if header.count(";") > header.count(",") else ","


def _default_data_path():
    """Find a dataset, preferring the small mini CSV for speed."""
    candidates = [
        "student-mat-mini.csv",
        os.path.join("datasets", "student-mat-mini.csv"),
        os.path.join("datasets", "student-mat.csv"),
        "student-mat.csv",
    ]
    # Look relative to the current working directory first, then the repo root,
    # so the code works no matter where pytest / python is launched from.
    for base in (Path.cwd(), REPO_ROOT):
        for rel in candidates:
            p = base / rel
            if p.is_file():
                return p
    raise FileNotFoundError(
        "Could not find student-mat-mini.csv or student-mat.csv in the repo root or datasets/."
    )


def load_data(path=None):
    """
    Load the student dataset and return it as a pandas DataFrame.

    - If ``path`` is None, prefer the mini dataset (repo root, then datasets/),
      falling back to the full UCI dataset.
    - The separator is detected automatically: the full UCI file uses ';',
      the mini file uses ','.
    """
    path = Path(path) if path is not None else _default_data_path()
    df = pd.read_csv(path, sep=_detect_separator(path))
    # The UCI file quotes some grade values; make sure grades are numeric.
    for col in GRADE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """Return basic summary statistics of the dataset."""
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
        "n_rows": int(len(df)),
        "at_risk_rate": float((df["G3"] < 10).mean()),
    }


def compute_correlations():
    """Return the correlation matrix of the numeric columns."""
    df = load_data()
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Turn the raw DataFrame into a fully numeric, [0,1]-scaled modeling table.

    - Target: ``at_risk = (G3 < 10).astype(int)``, computed from the raw data
      before any transformation.
    - Leakage: G1, G2, G3 (and any pre-existing ``at_risk`` column) are removed
      from the features.
    - Missing values: rows with no G3 (target undefined) are removed; missing
      feature values are imputed (median for numeric, mode for categorical).
      Rows are never dropped otherwise, so ``at_risk`` stays aligned with ``df``.
    - Categoricals are one-hot encoded; numeric columns are min-max scaled.

    Returns a DataFrame with the feature columns followed by ``at_risk``.
    """
    df = df.copy()
    df["G3"] = pd.to_numeric(df["G3"], errors="coerce")
    df = df[df["G3"].notna()]

    # Target is created first, from the raw grade.
    target = (df["G3"] < 10).astype(int)

    drop_cols = [c for c in GRADE_COLS + [TARGET] if c in df.columns]
    X = df.drop(columns=drop_cols)

    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    # Impute missing values.
    for c in num_cols:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())
    for c in cat_cols:
        if X[c].isna().any():
            mode = X[c].mode(dropna=True)
            X[c] = X[c].fillna(mode.iloc[0] if len(mode) else "missing")

    # Min-max scale numeric columns to [0, 1]; constant columns become 0.
    X_num = X[num_cols].astype(float)
    col_min, col_max = X_num.min(), X_num.max()
    col_range = (col_max - col_min).replace(0, 1.0)
    X_num = ((X_num - col_min) / col_range).clip(0.0, 1.0)

    # One-hot encode categoricals (already 0/1, so no further scaling needed).
    X_cat = pd.get_dummies(X[cat_cols].astype(str), dtype=float) if cat_cols else None

    parts = [X_num] if X_cat is None else [X_num, X_cat]
    processed = pd.concat(parts, axis=1)
    processed[TARGET] = target.values
    return processed


# -------------------------
# Section B: Gradient Boosting Pipeline
# -------------------------
def build_preprocessor():
    """
    ColumnTransformer that imputes + scales numeric columns and imputes +
    one-hot encodes any non-numeric columns. Columns are selected by dtype, so
    it works for raw and already-preprocessed frames alike.
    """
    from sklearn.compose import ColumnTransformer, make_column_selector
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", MinMaxScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ])


def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit ``Pipeline([("preprocessor", ...), ("classifier", GradientBoostingClassifier)])``.

    The preprocessor is fit on the training data only (inside the pipeline),
    so nothing from the validation split leaks into it.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    if X_train is None or y_train is None:
        raise ValueError("train_gb_pipeline requires X_train and y_train.")

    X_train = X_train if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train)
    y_train = np.asarray(y_train).ravel()

    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=RANDOM_STATE,
        )),
    ])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch)
# -------------------------
def _gini(counts):
    """Gini impurity for a (..., n_classes) array of class counts."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(total > 0, counts / total, 0.0)
    return 1.0 - (p ** 2).sum(axis=-1)


class DecisionTree:
    """
    CART-style binary classification tree using Gini impurity.

    ``class_weight="balanced"`` weights each class by n / (n_classes * count)
    when computing impurity and leaf majorities, which counteracts the ~2:1
    imbalance between passing and at-risk students.

    The tree is stored in ``self.tree`` as nested dicts:
      leaf:     {"leaf": True, "value": label, "proba": array over self.classes_}
      internal: {"leaf": False, "feature": j, "threshold": t, "left": ..., "right": ...}
    Samples with ``x[feature] <= threshold`` go left.
    """

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, class_weight=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features  # None, "sqrt", "log2", int or float
        self.class_weight = class_weight  # None or "balanced"
        self.random_state = random_state
        self.tree = None
        self.classes_ = None
        self.n_features_ = None

    # ----- helpers -----
    def _n_features_to_try(self, n_features):
        mf = self.max_features
        if mf is None:
            return n_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, float):
            return max(1, int(mf * n_features))
        return max(1, min(int(mf), n_features))

    def _leaf(self, y_idx):
        counts = np.bincount(y_idx, minlength=len(self.classes_)) * self._weights
        proba = counts / counts.sum()
        return {"leaf": True, "value": self.classes_[int(np.argmax(counts))], "proba": proba}

    def _best_split(self, X, y_idx):
        """Return (feature, threshold, gain) of the best Gini split, or None."""
        n, n_features = X.shape
        n_classes = len(self.classes_)
        parent_impurity = _gini(np.bincount(y_idx, minlength=n_classes) * self._weights)
        min_leaf = max(1, self.min_samples_leaf)

        features = self._rng.choice(n_features, self._n_features_to_try(n_features), replace=False)
        best = None
        # Accept zero-gain splits (like sklearn): on XOR-style data no single split
        # helps at the root, but splitting lets deeper levels separate the classes.
        best_gain = -1e-12

        one_hot = np.eye(n_classes)[y_idx] * self._weights  # weighted class indicators
        for j in features:
            order = np.argsort(X[:, j], kind="mergesort")
            xs = X[order, j]
            left_counts = np.cumsum(one_hot[order], axis=0)[:-1]   # split after position i
            right_counts = left_counts[-1] + one_hot[order][-1] - left_counts
            n_left = np.arange(1, n)
            n_right = n - n_left
            w_left = left_counts.sum(axis=1)
            w_right = right_counts.sum(axis=1)

            # Only split between distinct values and respect min_samples_leaf.
            valid = (xs[:-1] < xs[1:]) & (n_left >= min_leaf) & (n_right >= min_leaf)
            if not valid.any():
                continue

            weighted = (w_left * _gini(left_counts) + w_right * _gini(right_counts)) / (w_left + w_right)
            gain = parent_impurity - weighted
            gain[~valid] = -np.inf
            i = int(np.argmax(gain))
            if gain[i] > best_gain:
                best_gain = gain[i]
                best = (int(j), float((xs[i] + xs[i + 1]) / 2.0), float(gain[i]))
        return best

    def _build(self, X, y_idx, depth):
        """Recursively grow the tree."""
        if (
            len(np.unique(y_idx)) == 1
            or len(y_idx) < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return self._leaf(y_idx)

        split = self._best_split(X, y_idx)
        if split is None:
            return self._leaf(y_idx)

        j, thr, _ = split
        mask = X[:, j] <= thr
        return {
            "leaf": False,
            "feature": j,
            "threshold": thr,
            "left": self._build(X[mask], y_idx[mask], depth + 1),
            "right": self._build(X[~mask], y_idx[~mask], depth + 1),
        }

    def _traverse(self, x):
        node = self.tree
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node

    # ----- public API -----
    def fit(self, X, y, classes=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows.")
        if len(y) == 0:
            raise ValueError("Cannot fit a DecisionTree on an empty dataset.")
        # ``classes`` lets a forest give every tree the same class ordering.
        self.classes_ = np.unique(y) if classes is None else np.asarray(classes)
        y_idx = np.searchsorted(self.classes_, y)
        self.n_features_ = X.shape[1]
        self._rng = np.random.default_rng(self.random_state)
        counts = np.bincount(y_idx, minlength=len(self.classes_)).astype(float)
        if self.class_weight == "balanced":
            self._weights = np.where(counts > 0, len(y_idx) / (len(counts) * np.maximum(counts, 1)), 0.0)
        elif self.class_weight is None:
            self._weights = np.ones(len(self.classes_))
        else:
            raise ValueError("class_weight must be None or 'balanced'.")
        self.tree = self._build(X, y_idx, depth=0)
        return self

    def predict_proba(self, X):
        if self.tree is None:
            raise RuntimeError("DecisionTree must be fit before predicting.")
        X = np.asarray(X, dtype=float)
        return np.array([self._traverse(x)["proba"] for x in X])

    def predict(self, X):
        if self.tree is None:
            raise RuntimeError("DecisionTree must be fit before predicting.")
        X = np.asarray(X, dtype=float)
        return np.array([self._traverse(x)["value"] for x in X])


class RandomForest:
    """
    Bagged ensemble of from-scratch DecisionTrees.

    - fit: each tree is trained on a bootstrap sample (``sample_size`` rows drawn
      with replacement) and considers a random sqrt(n_features) subset of
      features at each split. Trees use class-balanced Gini by default.
    - predict: majority vote of the trees' predicted labels.
    """

    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42,
                 max_features="sqrt", min_samples_leaf=1, class_weight="balanced"):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        self.trees = []
        self.bootstrap_indices_ = []
        self.classes_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        n = len(X)
        if n != len(y):
            raise ValueError("X and y must have the same number of rows.")
        if n == 0:
            raise ValueError("Cannot fit a RandomForest on an empty dataset.")

        size = n if self.sample_size is None else int(self.sample_size)
        if size <= 0:
            raise ValueError("sample_size must be positive.")

        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        self.trees = []
        self.bootstrap_indices_ = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=size)  # bootstrap: sample WITH replacement
            tree = DecisionTree(
                max_depth=self.max_depth,
                max_features=self.max_features,
                min_samples_leaf=self.min_samples_leaf,
                class_weight=self.class_weight,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            tree.fit(X[idx], y[idx], classes=self.classes_)
            self.trees.append(tree)
            self.bootstrap_indices_.append(idx)
        return self

    def _check_fitted(self):
        if not self.trees:
            raise RuntimeError("RandomForest must be fit before predicting.")

    def predict(self, X):
        """Majority vote over the trees (ties go to the smaller class label)."""
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        all_preds = np.array([tree.predict(X) for tree in self.trees])  # (n_trees, n_rows)
        out = []
        for votes in all_preds.T:
            counts = Counter(votes.tolist())
            top = max(counts.values())
            out.append(min(label for label, c in counts.items() if c == top))
        return np.array(out)

    def predict_proba(self, X):
        """Average of the trees' leaf class probabilities (used for ROC-AUC)."""
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        return np.mean([tree.predict_proba(X) for tree in self.trees], axis=0)


# -------------------------
# Section D: Evaluation
# -------------------------
def evaluate_models(path=None, test_size=0.3, random_state=RANDOM_STATE, rf_params=None):
    """
    Train Gradient Boosting, the scratch Random Forest and a majority-class
    dummy on a stratified train/validation split, and return validation
    F1 and ROC-AUC for each.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import f1_score, roc_auc_score

    df = load_data(path)
    proc = preprocess_data(df)
    X = proc.drop(columns=[TARGET])
    y = proc[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    def scores(pred, proba):
        auc = roc_auc_score(yte, proba) if yte.nunique() > 1 else float("nan")
        return {"f1": f1_score(yte, pred, zero_division=0), "roc_auc": auc}

    results = {}
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    results["dummy"] = scores(dummy.predict(Xte), dummy.predict_proba(Xte)[:, 1])

    gb = train_gb_pipeline(Xtr, ytr)
    results["gradient_boosting"] = scores(gb.predict(Xte), gb.predict_proba(Xte)[:, 1])

    params = {"n_estimators": 50, "max_depth": 6, "random_state": random_state}
    params.update(rf_params or {})
    rf = RandomForest(**params).fit(Xtr.values, ytr.values)
    results["random_forest"] = scores(rf.predict(Xte.values), rf.predict_proba(Xte.values)[:, 1])
    return results


if __name__ == "__main__":
    for name in ("student-mat-mini.csv", "student-mat.csv"):
        p = REPO_ROOT / "datasets" / name
        if not p.is_file():
            continue
        print(f"\n== {name} (stratified 70/30 split, random_state=42) ==")
        for model, m in evaluate_models(p).items():
            print(f"  {model:<18} F1={m['f1']:.3f}  ROC-AUC={m['roc_auc']:.3f}")
