## Start Here — Course Project

This repo contains the starter code and tests for the Foundations of AI project.

### Project Instructions

Please read the Phase 1 project guides before coding:

> /docs/Phase1_Instructions.md
>
> /docs/Phase1_Instructions_FAQs.md

### Install dependencies
We highly suggest using the same python verison/environment you used for pacman projects to avoid compatibility issues.

```bash
pip install -r requirements.txt
```

### To verify your work

```bash
pytest tests/test_phase1_public.py
```

## Phase 2 (CS5100, solo): extensions on the full dataset

Code lives in `phase2/` and builds on the Phase 1 models in `student_project/`:

| Extension | Scope | File |
|---|---|---|
| Feature selection: GB-importance RFE, k chosen by nested CV | 1 | `phase2/feature_selection.py` |
| Stacking: Phase 1 GB + scratch RF + logistic regression (+ MLP), LR meta-learner | 1 | `phase2/stacking.py` |
| Neural network: from-scratch numpy MLP (backprop, Adam, dropout, L2, early stopping) | 3 | `phase2/mlp.py` |

Shared data loading, model wrappers and the evaluation protocol (5x5 repeated
stratified CV, corrected paired t-test) are in `phase2/common.py`.

```bash
python -m phase2.run_experiments          # reuses cached results in results/
python -m phase2.run_experiments --force  # recompute everything (~25 min)
pytest tests/                             # Phase 1 + Phase 2 tests
```

Outputs: `results/summary.md`, `results/comparisons.md` (tables), `report/figures/*.png`.
The report source is `report/phase2_report.tex` (compile with pdflatex, e.g. on Overleaf).
