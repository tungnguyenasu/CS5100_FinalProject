Paired over the same 25 folds. p: corrected repeated-CV t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004).

| model | vs | metric | mean diff | wins/25 | corrected p |
|---|---|---|---|---|---|
| GB + RFE (nested k) | GB (Phase 1) | roc_auc | -0.014 | 4 | 0.578 |
| GB + RFE (nested k) | GB (Phase 1) | pr_auc | -0.014 | 5 | 0.656 |
| GB + RFE (nested k) | GB (Phase 1) | f1 | -0.008 | 7 | 0.782 |
| GB + RFE (nested k) | GB (Phase 1) | bal_acc | -0.006 | 7 | 0.744 |
| RF + RFE (nested k) | RF (Phase 1, scratch) | roc_auc | -0.011 | 4 | 0.462 |
| RF + RFE (nested k) | RF (Phase 1, scratch) | pr_auc | +0.005 | 10 | 0.725 |
| RF + RFE (nested k) | RF (Phase 1, scratch) | f1 | +0.022 | 15 | 0.549 |
| RF + RFE (nested k) | RF (Phase 1, scratch) | bal_acc | +0.010 | 14 | 0.622 |
| LR + RFE (nested k) | Logistic regression | roc_auc | +0.011 | 16 | 0.611 |
| LR + RFE (nested k) | Logistic regression | pr_auc | +0.032 | 16 | 0.282 |
| LR + RFE (nested k) | Logistic regression | f1 | +0.021 | 15 | 0.556 |
| LR + RFE (nested k) | Logistic regression | bal_acc | +0.023 | 15 | 0.417 |
| MLP + RFE (nested k) | MLP (scratch) | roc_auc | +0.034 | 18 | 0.238 |
| MLP + RFE (nested k) | MLP (scratch) | pr_auc | +0.069 | 21 | 0.092 |
| MLP + RFE (nested k) | MLP (scratch) | f1 | +0.044 | 18 | 0.224 |
| MLP + RFE (nested k) | MLP (scratch) | bal_acc | +0.045 | 23 | 0.076 |
| LR + ANOVA top-10 | Logistic regression | roc_auc | -0.015 | 6 | 0.477 |
| LR + ANOVA top-10 | Logistic regression | pr_auc | +0.010 | 13 | 0.678 |
| LR + ANOVA top-10 | Logistic regression | f1 | -0.035 | 7 | 0.297 |
| LR + ANOVA top-10 | Logistic regression | bal_acc | -0.018 | 8 | 0.477 |
| RF + MI top-10 | RF (Phase 1, scratch) | roc_auc | -0.037 | 7 | 0.291 |
| RF + MI top-10 | RF (Phase 1, scratch) | pr_auc | -0.014 | 10 | 0.741 |
| RF + MI top-10 | RF (Phase 1, scratch) | f1 | +0.020 | 12 | 0.685 |
| RF + MI top-10 | RF (Phase 1, scratch) | bal_acc | -0.003 | 12 | 0.926 |
| MLP (scratch) | MLP, no dropout / L2 | roc_auc | +0.012 | 15 | 0.664 |
| MLP (scratch) | MLP, no dropout / L2 | pr_auc | +0.021 | 16 | 0.451 |
| MLP (scratch) | MLP, no dropout / L2 | f1 | +0.010 | 13 | 0.751 |
| MLP (scratch) | MLP, no dropout / L2 | bal_acc | +0.007 | 12 | 0.754 |
| MLP (scratch) | MLP, 1 network (no averaging) | roc_auc | +0.029 | 16 | 0.298 |
| MLP (scratch) | MLP, 1 network (no averaging) | pr_auc | +0.041 | 20 | 0.130 |
| MLP (scratch) | MLP, 1 network (no averaging) | f1 | +0.030 | 17 | 0.414 |
| MLP (scratch) | MLP, 1 network (no averaging) | bal_acc | +0.028 | 16 | 0.406 |
| MLP (scratch) | GB (Phase 1) | roc_auc | -0.000 | 11 | 0.995 |
| MLP (scratch) | GB (Phase 1) | pr_auc | -0.016 | 10 | 0.706 |
| MLP (scratch) | GB (Phase 1) | f1 | +0.065 | 20 | 0.150 |
| MLP (scratch) | GB (Phase 1) | bal_acc | +0.006 | 14 | 0.844 |
| MLP + RFE (nested k) | GB (Phase 1) | roc_auc | +0.034 | 17 | 0.281 |
| MLP + RFE (nested k) | GB (Phase 1) | pr_auc | +0.053 | 20 | 0.224 |
| MLP + RFE (nested k) | GB (Phase 1) | f1 | +0.109 | 22 | 0.024 |
| MLP + RFE (nested k) | GB (Phase 1) | bal_acc | +0.051 | 21 | 0.095 |
| MLP + RFE (nested k) | RF (Phase 1, scratch) | roc_auc | +0.012 | 11 | 0.664 |
| MLP + RFE (nested k) | RF (Phase 1, scratch) | pr_auc | +0.030 | 15 | 0.417 |
| MLP + RFE (nested k) | RF (Phase 1, scratch) | f1 | +0.088 | 22 | 0.031 |
| MLP + RFE (nested k) | RF (Phase 1, scratch) | bal_acc | +0.035 | 20 | 0.162 |
| Stacking (GB, RF, LR) | GB (Phase 1) | roc_auc | +0.023 | 21 | 0.077 |
| Stacking (GB, RF, LR) | GB (Phase 1) | pr_auc | +0.018 | 19 | 0.281 |
| Stacking (GB, RF, LR) | GB (Phase 1) | f1 | +0.081 | 21 | 0.048 |
| Stacking (GB, RF, LR) | GB (Phase 1) | bal_acc | +0.021 | 17 | 0.457 |
| Stacking (GB, RF, LR) | RF (Phase 1, scratch) | roc_auc | +0.001 | 10 | 0.945 |
| Stacking (GB, RF, LR) | RF (Phase 1, scratch) | pr_auc | -0.006 | 10 | 0.767 |
| Stacking (GB, RF, LR) | RF (Phase 1, scratch) | f1 | +0.060 | 23 | 0.052 |
| Stacking (GB, RF, LR) | RF (Phase 1, scratch) | bal_acc | +0.005 | 14 | 0.830 |
| Stacking (GB, RF, LR) | Logistic regression | roc_auc | +0.007 | 16 | 0.615 |
| Stacking (GB, RF, LR) | Logistic regression | pr_auc | +0.013 | 15 | 0.622 |
| Stacking (GB, RF, LR) | Logistic regression | f1 | -0.009 | 9 | 0.728 |
| Stacking (GB, RF, LR) | Logistic regression | bal_acc | -0.007 | 9 | 0.713 |
| Stacking (GB, RF, LR) | Soft voting (GB, RF, LR) | roc_auc | -0.003 | 7 | 0.336 |
| Stacking (GB, RF, LR) | Soft voting (GB, RF, LR) | pr_auc | -0.007 | 7 | 0.188 |
| Stacking (GB, RF, LR) | Soft voting (GB, RF, LR) | f1 | +0.041 | 18 | 0.260 |
| Stacking (GB, RF, LR) | Soft voting (GB, RF, LR) | bal_acc | +0.004 | 13 | 0.886 |
| Stacking (GB, RF, LR, MLP) | Stacking (GB, RF, LR) | roc_auc | +0.001 | 14 | 0.726 |
| Stacking (GB, RF, LR, MLP) | Stacking (GB, RF, LR) | pr_auc | -0.001 | 14 | 0.864 |
| Stacking (GB, RF, LR, MLP) | Stacking (GB, RF, LR) | f1 | -0.002 | 4 | 0.719 |
| Stacking (GB, RF, LR, MLP) | Stacking (GB, RF, LR) | bal_acc | -0.002 | 4 | 0.689 |
| Stacking + RFE (GB, RF, LR, MLP) | Stacking (GB, RF, LR) | roc_auc | +0.001 | 11 | 0.956 |
| Stacking + RFE (GB, RF, LR, MLP) | Stacking (GB, RF, LR) | pr_auc | +0.018 | 18 | 0.283 |
| Stacking + RFE (GB, RF, LR, MLP) | Stacking (GB, RF, LR) | f1 | +0.019 | 15 | 0.471 |
| Stacking + RFE (GB, RF, LR, MLP) | Stacking (GB, RF, LR) | bal_acc | +0.020 | 16 | 0.333 |
| Stacking + RFE (GB, RF, LR, MLP) | GB (Phase 1) | roc_auc | +0.024 | 18 | 0.247 |
| Stacking + RFE (GB, RF, LR, MLP) | GB (Phase 1) | pr_auc | +0.036 | 21 | 0.157 |
| Stacking + RFE (GB, RF, LR, MLP) | GB (Phase 1) | f1 | +0.100 | 23 | 0.012 |
| Stacking + RFE (GB, RF, LR, MLP) | GB (Phase 1) | bal_acc | +0.041 | 21 | 0.092 |
| Stacking + RFE (GB, RF, LR, MLP) | RF (Phase 1, scratch) | roc_auc | +0.002 | 11 | 0.918 |
| Stacking + RFE (GB, RF, LR, MLP) | RF (Phase 1, scratch) | pr_auc | +0.012 | 15 | 0.606 |
| Stacking + RFE (GB, RF, LR, MLP) | RF (Phase 1, scratch) | f1 | +0.079 | 22 | 0.029 |
| Stacking + RFE (GB, RF, LR, MLP) | RF (Phase 1, scratch) | bal_acc | +0.026 | 20 | 0.286 |
