"""
Run every Phase 2 experiment on the full UCI dataset and write the results.

    python -m phase2.run_experiments            # reuse cached per-fold results
    python -m phase2.run_experiments --force    # recompute everything (~25 min)

Protocol: 5-fold stratified CV repeated 5 times (25 folds, seed 42), the same
folds for every model, so all comparisons are paired. Every fitted component
(scalers, feature selection incl. the choice of k, stacking meta-learner,
early-stopping split) is learned on the training fold only.

Outputs:
    results/folds/<key>.csv      per-fold metrics of each model
    results/extra/<key>.json     per-fold extras (chosen k, selected features, meta weights)
    results/summary.csv/.md      mean (std) of every metric for every model
    results/comparisons.csv/.md  paired comparisons with corrected t-test p-values
    results/fs_feature_frequency.csv, results/stacking_meta_weights.csv
    report/figures/*.png         figures used in the report
    report/tables/*.tex          LaTeX tables \\input by report/phase2_report.tex
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from .common import (
    REPO_ROOT, Phase1GB, Phase1RF, SklearnModel, compare, cv_splits, load_full_dataset,
    logistic_regression, score, summarize,
)
from .feature_selection import K_GRID, FilterSelected, RFESelected
from .mlp import MLPClassifier
from .stacking import SoftVoting, StackingEnsemble

RESULTS = REPO_ROOT / "results"
FIGURES = REPO_ROOT / "report" / "figures"
TABLES = REPO_ROOT / "report" / "tables"


# ---------------------------------------------------------------------------
# Experiment definitions: key -> (display name, factory, extras function)
# ---------------------------------------------------------------------------
def dummy():
    return SklearnModel(lambda: DummyClassifier(strategy="prior"), "Majority-class dummy")


BASES = {"GB": Phase1GB, "RF": Phase1RF, "LR": logistic_regression, "MLP": MLPClassifier}
P1_STACK = [("GB", Phase1GB, False), ("RF", Phase1RF, True), ("LR", logistic_regression, True)]
P1_MLP_STACK = P1_STACK + [("MLP", MLPClassifier, True)]


def rfe_extras(model):
    return {"k": int(model.k_), "selected": model.selected_.tolist(),
            "inner_scores": {str(k): v for k, v in getattr(model, "inner_scores_", {}).items()}}


def stack_extras(model):
    out = {"meta_weights": {k: float(v) for k, v in model.meta_weights_.items()},
           "meta_intercept": float(model.meta_.intercept_[0])}
    if model.select_features:
        out.update({"k": int(model.k_), "selected": model.selected_.tolist()})
    return out


def mlp_extras(model):
    return {"best_epochs": [int(e) for e in model.best_epochs_]}


def experiments():
    E = {}
    # Phase 1 baselines (+ logistic regression, the third stacking base model).
    E["base_dummy"] = ("Majority-class dummy", dummy, None)
    E["base_gb"] = ("GB (Phase 1)", Phase1GB, None)
    E["base_rf"] = ("RF (Phase 1, scratch)", Phase1RF, None)
    E["base_lr"] = ("Logistic regression", logistic_regression, None)

    # Extension 1a: univariate filters (negative result kept for the report).
    for b in ["GB", "RF", "LR"]:
        for method in ["anova", "mi"]:
            E[f"fs_filter_{method}_{b.lower()}"] = (
                f"{b} + {method.upper()} top-10",
                (lambda b=b, m=method: FilterSelected(BASES[b], 10, m)), None)

    # Extension 1b: GB-importance RFE at fixed k (descriptive curve).
    for b in BASES:
        for k in K_GRID:
            E[f"fs_rfe_k{k}_{b.lower()}"] = (
                f"{b} + RFE k={k}", (lambda b=b, k=k: RFESelected(BASES[b], k=k)), rfe_extras)

    # Extension 1c: RFE with k chosen by inner CV (nested; the honest estimate).
    for b in BASES:
        E[f"fs_rfe_nested_{b.lower()}"] = (
            f"{b} + RFE (nested k)", (lambda b=b: RFESelected(BASES[b])), rfe_extras)

    # Extension 3: scratch MLP, all features, plus ablations of its regularisers.
    E["mlp_default"] = ("MLP (scratch)", MLPClassifier, mlp_extras)
    E["mlp_no_reg"] = ("MLP, no dropout / L2",
                       lambda: MLPClassifier(dropout=0.0, l2=0.0), mlp_extras)
    E["mlp_no_es"] = ("MLP, no early stopping",
                      lambda: MLPClassifier(patience=10_000, max_epochs=300, val_fraction=0.2), mlp_extras)
    E["mlp_single"] = ("MLP, 1 network (no averaging)",
                       lambda: MLPClassifier(n_ensemble=1), mlp_extras)
    E["mlp_wide"] = ("MLP, wider (64,32)",
                     lambda: MLPClassifier(hidden=(64, 32)), mlp_extras)

    # Extension 2: stacking.
    E["ens_vote_p1"] = ("Soft voting (GB, RF, LR)", lambda: SoftVoting(P1_STACK), None)
    E["ens_stack_p1"] = ("Stacking (GB, RF, LR)",
                         lambda: StackingEnsemble(P1_STACK, name="Stacking (GB, RF, LR)"), stack_extras)
    E["ens_stack_p1_mlp"] = ("Stacking (GB, RF, LR, MLP)",
                             lambda: StackingEnsemble(P1_MLP_STACK), stack_extras)
    E["ens_stack_fs"] = ("Stacking + RFE (GB, RF, LR, MLP)",
                         lambda: StackingEnsemble(P1_MLP_STACK, select_features=True), stack_extras)
    return E


# ---------------------------------------------------------------------------
# Running with a per-experiment cache
# ---------------------------------------------------------------------------
def run_one(key, name, factory, extras_fn, X, y, splits, force):
    fold_path = RESULTS / "folds" / f"{key}.csv"
    extra_path = RESULTS / "extra" / f"{key}.json"
    if fold_path.exists() and not force:
        return pd.read_csv(fold_path)
    t0 = time.time()
    rows, extras = [], []
    for k, (tr, te) in enumerate(splits):
        model = factory().fit(X[tr], y[tr])
        proba = model.predict_proba(X[te])[:, 1]
        rows.append({"fold": k, **score(y[te], proba, model.predict(X[te]))})
        if extras_fn:
            extras.append(extras_fn(model))
    df = pd.DataFrame(rows)
    fold_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(fold_path, index=False)
    if extras_fn:
        extra_path.parent.mkdir(parents=True, exist_ok=True)
        extra_path.write_text(json.dumps(extras, indent=1))
    m = df.mean(numeric_only=True)
    print(f"  {name:<36} AUC={m.roc_auc:.3f} PR-AUC={m.pr_auc:.3f} F1={m.f1:.3f} "
          f"BalAcc={m.bal_acc:.3f}  [{time.time() - t0:.0f}s]", flush=True)
    return df


def load_extras(key):
    p = RESULTS / "extra" / f"{key}.json"
    return json.loads(p.read_text()) if p.exists() else []


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def fmt(mean, std):
    return f"{mean:.3f} ({std:.3f})"


def write_summary(results, names):
    summ = summarize({names[k]: v for k, v in results.items()})
    summ.insert(0, "key", list(results.keys()))
    summ.to_csv(RESULTS / "summary.csv", index=False)
    lines = ["| key | model | ROC-AUC | PR-AUC | F1 | Balanced acc. |", "|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        lines.append(f"| {r.key} | {r.model} | {fmt(r.roc_auc, r.roc_auc_std)} | "
                     f"{fmt(r.pr_auc, r.pr_auc_std)} | {fmt(r.f1, r.f1_std)} | "
                     f"{fmt(r.bal_acc, r.bal_acc_std)} |")
    (RESULTS / "summary.md").write_text(
        "Mean (std) over 25 folds (5x5 repeated stratified CV, full dataset, n=395).\n\n"
        + "\n".join(lines) + "\n")
    return summ


COMPARISONS = [
    # (new, reference) — "does the extension improve on what it is added to?"
    ("fs_rfe_nested_gb", "base_gb"), ("fs_rfe_nested_rf", "base_rf"),
    ("fs_rfe_nested_lr", "base_lr"), ("fs_rfe_nested_mlp", "mlp_default"),
    ("fs_filter_anova_lr", "base_lr"), ("fs_filter_mi_rf", "base_rf"),
    ("mlp_default", "mlp_no_reg"), ("mlp_default", "mlp_single"),
    ("mlp_default", "base_gb"), ("fs_rfe_nested_mlp", "base_gb"), ("fs_rfe_nested_mlp", "base_rf"),
    ("ens_stack_p1", "base_gb"), ("ens_stack_p1", "base_rf"), ("ens_stack_p1", "base_lr"),
    ("ens_stack_p1", "ens_vote_p1"), ("ens_stack_p1_mlp", "ens_stack_p1"),
    ("ens_stack_fs", "ens_stack_p1"), ("ens_stack_fs", "base_gb"), ("ens_stack_fs", "base_rf"),
]


def write_comparisons(results, names, splits):
    rows = []
    for a, b in COMPARISONS:
        for metric in ["roc_auc", "pr_auc", "f1", "bal_acc"]:
            c = compare(results[a], results[b], splits, metric)
            rows.append({"model": names[a], "vs": names[b], **c})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "comparisons.csv", index=False)
    lines = ["| model | vs | metric | mean diff | wins/25 | corrected p |", "|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r.model} | {r.vs} | {r.metric} | {r['diff']:+.3f} | {r['wins']} | {r['p_corrected']:.3f} |")
    (RESULTS / "comparisons.md").write_text(
        "Paired over the same 25 folds. p: corrected repeated-CV t-test "
        "(Nadeau & Bengio 2003; Bouckaert & Frank 2004).\n\n" + "\n".join(lines) + "\n")
    return df


def write_fs_frequency(feature_names):
    """How often each feature was kept by the nested RFE (LR downstream), over 25 folds."""
    extras = load_extras("fs_rfe_nested_lr")
    counts = np.zeros(len(feature_names), dtype=int)
    for e in extras:
        counts[e["selected"]] += 1
    df = pd.DataFrame({"feature": feature_names, "times_selected": counts})
    df = df.sort_values("times_selected", ascending=False)
    df.to_csv(RESULTS / "fs_feature_frequency.csv", index=False)
    ks = {b: [e["k"] for e in load_extras(f"fs_rfe_nested_{b.lower()}")] for b in BASES}
    pd.DataFrame(ks).to_csv(RESULTS / "fs_chosen_k.csv", index_label="fold")
    return df, ks


def write_base_correlations(X, y, splits, force=False):
    """
    Mean Spearman rank correlation between the base models' test-fold predictions.
    Highly correlated bases leave stacking little to combine.
    """
    path = RESULTS / "base_prediction_correlations.csv"
    if path.exists() and not force:
        return pd.read_csv(path, index_col=0)
    from scipy.stats import spearmanr
    models = {"GB": Phase1GB, "RF": Phase1RF, "LR": logistic_regression, "MLP": MLPClassifier}
    mats = []
    for tr, te in splits:
        P = np.column_stack([f().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for f in models.values()])
        mats.append(spearmanr(P).correlation)
    df = pd.DataFrame(np.mean(mats, axis=0), index=list(models), columns=list(models))
    df.to_csv(path)
    return df


def write_meta_weights():
    rows = []
    for key in ["ens_stack_p1", "ens_stack_p1_mlp", "ens_stack_fs"]:
        for e in load_extras(key):
            rows.append({"ensemble": key, **e["meta_weights"]})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "stacking_meta_weights.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# LaTeX tables for the report
# ---------------------------------------------------------------------------
METRICS = [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("f1", "F1"), ("bal_acc", "Bal.\\ acc.")]


def _tex_escape(s):
    return s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


def tex_metric_table(results, names, keys, path, groups=None):
    """Mean (std) per metric; best mean per column in bold. groups: {key: midrule-before}."""
    best = {m: max(results[k][m].mean() for k in keys) for m, _ in METRICS}
    lines = ["\\begin{tabular}{l" + "c" * len(METRICS) + "}", "\\toprule",
             "Model & " + " & ".join(h for _, h in METRICS) + " \\\\", "\\midrule"]
    for k in keys:
        if groups and k in groups:
            lines.append("\\midrule")
        cells = []
        for m, _ in METRICS:
            mu, sd = results[k][m].mean(), results[k][m].std(ddof=1)
            cell = f"{mu:.3f}"
            cells.append(("\\textbf{" + cell + "}" if abs(mu - best[m]) < 5e-4 else cell)
                         + f" {{\\scriptsize ({sd:.3f})}}")
        lines.append(_tex_escape(names[k]) + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def tex_comparison_table(results, names, pairs, splits, path):
    """Paired differences (new - reference) with wins/25 and corrected p, for AUC and F1."""
    lines = ["\\begin{tabular}{llcccccc}", "\\toprule",
             " & & \\multicolumn{3}{c}{ROC-AUC} & \\multicolumn{3}{c}{F1} \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
             "Model & vs. & $\\Delta$ & wins & $p$ & $\\Delta$ & wins & $p$ \\\\", "\\midrule"]
    for a, b in pairs:
        cells = []
        for m in ["roc_auc", "f1"]:
            c = compare(results[a], results[b], splits, m)
            cells += [f"{c['diff']:+.3f}", f"{c['wins']}/{c['folds']}", f"{c['p_corrected']:.3f}"]
        lines.append(f"{_tex_escape(names[a])} & {_tex_escape(names[b])} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_latex_tables(results, names, splits):
    TABLES.mkdir(parents=True, exist_ok=True)
    tex_metric_table(results, names, ["base_dummy", "base_gb", "base_rf", "base_lr"],
                     TABLES / "baselines.tex")
    tex_metric_table(results, names,
                     ["base_gb", "fs_filter_anova_gb", "fs_filter_mi_gb", "fs_rfe_nested_gb",
                      "base_rf", "fs_filter_anova_rf", "fs_filter_mi_rf", "fs_rfe_nested_rf",
                      "base_lr", "fs_filter_anova_lr", "fs_filter_mi_lr", "fs_rfe_nested_lr",
                      "mlp_default", "fs_rfe_nested_mlp"],
                     TABLES / "feature_selection.tex",
                     groups={"base_rf": 1, "base_lr": 1, "mlp_default": 1})
    tex_comparison_table(results, names,
                         [("fs_rfe_nested_gb", "base_gb"), ("fs_rfe_nested_rf", "base_rf"),
                          ("fs_rfe_nested_lr", "base_lr"), ("fs_rfe_nested_mlp", "mlp_default")],
                         splits, TABLES / "fs_comparisons.tex")
    tex_metric_table(results, names,
                     ["mlp_default", "mlp_no_reg", "mlp_no_es", "mlp_single", "mlp_wide",
                      "fs_rfe_nested_mlp", "base_gb", "base_rf"],
                     TABLES / "mlp.tex", groups={"fs_rfe_nested_mlp": 1})
    tex_comparison_table(results, names,
                         [("mlp_default", "mlp_no_reg"), ("mlp_default", "mlp_no_es"),
                          ("mlp_default", "mlp_single"), ("mlp_default", "base_gb"),
                          ("fs_rfe_nested_mlp", "base_gb"), ("fs_rfe_nested_mlp", "base_rf")],
                         splits, TABLES / "mlp_comparisons.tex")
    tex_metric_table(results, names,
                     ["base_gb", "base_rf", "base_lr", "ens_vote_p1", "ens_stack_p1",
                      "ens_stack_p1_mlp", "ens_stack_fs"],
                     TABLES / "stacking.tex", groups={"ens_vote_p1": 1})
    tex_comparison_table(results, names,
                         [("ens_stack_p1", "base_gb"), ("ens_stack_p1", "base_rf"),
                          ("ens_stack_p1", "base_lr"), ("ens_stack_p1", "ens_vote_p1"),
                          ("ens_stack_p1_mlp", "ens_stack_p1"), ("ens_stack_fs", "ens_stack_p1"),
                          ("ens_stack_fs", "base_gb"), ("ens_stack_fs", "base_rf")],
                         splits, TABLES / "stacking_comparisons.tex")
    # Meta-learner weights: mean (std) over folds.
    mw = write_meta_weights()
    lines = ["\\begin{tabular}{lcccc}", "\\toprule", "Ensemble & GB & RF & LR & MLP \\\\", "\\midrule"]
    for key in ["ens_stack_p1", "ens_stack_p1_mlp", "ens_stack_fs"]:
        sub = mw[mw.ensemble == key]
        cells = []
        for c in ["GB", "RF", "LR", "MLP"]:
            cells.append(f"{sub[c].mean():.2f} ({sub[c].std(ddof=1):.2f})"
                         if c in sub and sub[c].notna().any() else "--")
        lines.append(f"{_tex_escape(names[key])} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "meta_weights.tex").write_text("\n".join(lines) + "\n")
    # Base-model prediction correlations.
    X, y, _ = load_full_dataset()
    corr = write_base_correlations(X, y, splits)
    cols = list(corr.columns)
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             " & " + " & ".join(cols) + " \\\\", "\\midrule"]
    for i, r in enumerate(cols):
        cells = [f"{corr.loc[r, c]:.2f}" if j <= i else "" for j, c in enumerate(cols)]
        lines.append(r + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "base_correlations.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Figures (reference palette: categorical slots in fixed order, recessive axes)
# ---------------------------------------------------------------------------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # slots 1-4
GRAY = "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_figures(results, names, feature_names, fs_freq):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelcolor": TEXT,
                         "savefig.dpi": 200, "savefig.bbox": "tight"})

    # 1) ROC-AUC vs number of RFE-selected features.
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    n_all = len(feature_names)
    ks = list(K_GRID) + [n_all]
    full_key = {"GB": "base_gb", "RF": "base_rf", "LR": "base_lr", "MLP": "mlp_default"}
    ends = {}
    for color, b in zip(SERIES, BASES):
        means = [results[f"fs_rfe_k{k}_{b.lower()}"]["roc_auc"].mean() for k in K_GRID]
        means.append(results[full_key[b]]["roc_auc"].mean())
        ax.plot(ks, means, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=b)
        ends[b] = means[-1]
    # Direct end labels, nudged apart so coincident end points stay readable.
    min_gap, placed = 0.0035, []
    for b, v in sorted(ends.items(), key=lambda kv: kv[1]):
        pos = max(v, placed[-1] + min_gap) if placed else v
        placed.append(pos)
        ax.annotate(b, (ks[-1], v), xytext=(ks[-1] + 1.5, pos), textcoords="data",
                    va="center", color=TEXT, fontsize=9)
    ax.set_xticks(ks)
    ax.set_xlabel("Number of features kept by GB-importance RFE (56 = all)")
    ax.set_ylabel("Mean ROC-AUC (25 folds)")
    ax.set_title("Feature selection: ROC-AUC vs. subset size", loc="left", color=TEXT)
    ax.legend(frameon=False, ncol=4, loc="lower right")
    _style(ax)
    fig.savefig(FIGURES / "fig_fs_curve.png")
    plt.close(fig)

    # 2) Selection frequency of the top features (nested RFE, LR downstream).
    top = fs_freq.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.barh(top["feature"], top["times_selected"], color=SERIES[0], height=0.7)
    for yv, v in enumerate(top["times_selected"]):
        ax.text(v + 0.3, yv, str(v), va="center", color=TEXT, fontsize=8)
    ax.set_xlim(0, 27)
    ax.set_xlabel("Folds (of 25) in which the feature was selected")
    ax.set_title("Most frequently selected features (nested RFE)", loc="left", color=TEXT)
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.savefig(FIGURES / "fig_fs_features.png")
    plt.close(fig)

    # 3) MLP learning curves on one split (train vs early-stopping validation loss).
    X, y, _ = load_full_dataset()
    tr, _te = cv_splits(y)[0]
    mlp = MLPClassifier(n_ensemble=1, patience=10_000, max_epochs=300).fit(X[tr], y[tr])
    mlp_es = MLPClassifier(n_ensemble=1).fit(X[tr], y[tr])
    hist = np.array(mlp.histories_[0])
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ep = np.arange(1, len(hist) + 1)
    ax.plot(ep, hist[:, 0], color=SERIES[0], linewidth=2, label="Training loss")
    ax.plot(ep, hist[:, 1], color=SERIES[1], linewidth=2, label="Validation loss")
    best = mlp_es.best_epochs_[0] + 1
    ax.axvline(best, color=GRAY, linewidth=1, linestyle="--")
    ax.annotate(f"early stop restores epoch {best}", (best, ax.get_ylim()[1]),
                xytext=(4, -12), textcoords="offset points", color=TEXT2, fontsize=8)
    ax.annotate("training", (ep[-1], hist[-1, 0]), xytext=(4, 0), textcoords="offset points",
                va="center", color=TEXT, fontsize=9)
    ax.annotate("validation", (ep[-1], hist[-1, 1]), xytext=(4, 0), textcoords="offset points",
                va="center", color=TEXT, fontsize=9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Class-weighted cross-entropy")
    ax.set_title("Scratch MLP: training vs. validation loss (one fold)", loc="left", color=TEXT)
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.45))
    _style(ax)
    fig.savefig(FIGURES / "fig_mlp_learning_curve.png")
    plt.close(fig)

    # 4) Per-fold ROC-AUC distribution of the headline models.
    keys = ["base_gb", "base_rf", "base_lr", "mlp_default", "fs_rfe_nested_lr",
            "fs_rfe_nested_mlp", "ens_stack_p1", "ens_stack_fs"]
    phase1 = {"base_gb", "base_rf"}
    data = [results[k]["roc_auc"].to_numpy() for k in keys]
    labels = [names[k] for k in keys]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops={"color": TEXT, "linewidth": 1.5},
                    whiskerprops={"color": TEXT2}, capprops={"color": TEXT2})
    rng = np.random.default_rng(0)
    for i, (k, d) in enumerate(zip(keys, data), start=1):
        color = GRAY if k in phase1 else SERIES[0]
        bp["boxes"][i - 1].set(facecolor=color + "33", edgecolor=color, linewidth=1.2)
        ax.scatter(d, i + rng.uniform(-0.15, 0.15, len(d)), s=10, color=color,
                   edgecolor="white", linewidth=0.5, zorder=3)
        ax.scatter([d.mean()], [i], marker="D", s=28, color=TEXT, zorder=4)
    ax.set_yticks(range(1, len(keys) + 1), labels)
    ax.set_xlabel("ROC-AUC per fold (diamond = mean)")
    ax.set_title("Phase 1 models (gray) vs. models added in Phase 2 (blue)", loc="left", color=TEXT)
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.savefig(FIGURES / "fig_auc_by_model.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="recompute cached results")
    ap.add_argument("--only", default="", help="comma-separated key prefixes to run")
    args = ap.parse_args()

    X, y, feature_names = load_full_dataset()
    splits = cv_splits(y)
    print(f"Full dataset: {X.shape[0]} students, {X.shape[1]} features, "
          f"{y.mean():.1%} at risk; {len(splits)} CV folds")

    E = experiments()
    prefixes = [p for p in args.only.split(",") if p]
    results, names = {}, {}
    for key, (name, factory, extras_fn) in E.items():
        if prefixes and not any(key.startswith(p) for p in prefixes):
            if (RESULTS / "folds" / f"{key}.csv").exists():
                results[key], names[key] = pd.read_csv(RESULTS / "folds" / f"{key}.csv"), name
            continue
        results[key] = run_one(key, name, factory, extras_fn, X, y, splits, args.force)
        names[key] = name

    if len(results) < len(E):
        print("Some experiments have no results yet; skipping tables and figures.")
        return
    write_summary(results, names)
    write_comparisons(results, names, splits)
    fs_freq, _ = write_fs_frequency(feature_names)
    write_meta_weights()
    write_latex_tables(results, names, splits)
    make_figures(results, names, feature_names, fs_freq)
    print(f"Wrote tables to {RESULTS} and {TABLES}, figures to {FIGURES}")


if __name__ == "__main__":
    main()
