# Experiment summary

At cycle 100, Elastic net was the lowest-cross-validation-MAE all-feature classical life model. It achieved mean absolute errors of 79.1 cycles on the primary test and 256.2 cycles on the secondary test. The corresponding training-median errors were 243.4 and 505.0 cycles.

The verified cohort includes 124 cells with 100,501 cell-cycle records. The evaluation export contains 20,154 held-out predictions and 488 partition-specific metric rows, including feature ablations and multiple prediction targets. Rows across models are repeated evaluations of the same batteries.

## Observed performance

| 100-cycle experiment | Primary | Secondary |
| --- | ---: | ---: |
| Elastic net life MAE (cycles) | 79.1 | 256.2 |
| 95% cell-bootstrap MAE interval (cycles) | 53.1–111.6 | 163.0–361.5 |
| Life RMSE (cycles) | 127.3 | 416.3 |
| Life MAPE (%) | 15.4 | 20.9 |
| Life R² | 0.894 | -0.866 |
| Life bias (cycles) | 0.4 | -238.1 |
| +100 capacity MAE (Ah), same estimator family | 0.0062 | 0.0009 |
| Eligible +100 capacity cells | 42 | 40 |

The life model family was selected using grouped training CV at 100 cycles. Every capacity fit used its own training targets. Compact and full neural, classical, ablation and window comparisons are available in `artifacts/metrics/model_comparison.csv`. Bootstrap intervals describe test-sample uncertainty conditional on fitted models.

The generated academic report is 25 pages. The presentation contains 15 slides. Figures and numerical values are read from this run’s saved artifacts.
