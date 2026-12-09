## <span style="text-decoration: underline; text-underline-offset: 5px;">Note:</span> <span style="font-weight: normal;">How to read the threshold tables</span>

Each model gives every BCC sample a score from 0 to 1. Samples at or above the threshold are
called PDAC; samples below it are called "not PDAC". Comparing that call with the true
diagnosis puts every sample in one of four boxes:

| | Model says PDAC | Model says not PDAC |
| --- | --- | --- |
| **Has PDAC** | **TP** (true positive): cancer caught | **FN** (false negative): cancer missed |
| **No PDAC** | **FP** (false positive): false alarm | **TN** (true negative): correctly cleared |

- **Sensitivity** = TP / (TP + FN): of the people who have PDAC, the share the model catches.
  0.81 means 81 of every 100 cancers are found and 19 are missed.
- **Specificity** = TN / (TN + FP): of the people without PDAC, the share the model correctly
  clears. 0.78 means 78 of every 100 are cleared and 22 get a false alarm.
- **Threshold**: lowering it catches more cancers (higher sensitivity) but raises more false
  alarms (lower specificity); raising it does the opposite. It is chosen with the F2 rule,
  which counts a missed cancer as twice as bad as a false alarm.
- **Who counts as "not PDAC"** depends on the task: everyone else (healthy, benign pancreas
  disease and other cancers) for pdac_vs_all, people without cancer for pdac_vs_non_cancer, and
  people with benign pancreas disease for pdac_vs_benign.
- **The 95% CI** is the range the true value plausibly lies in. BCC has only 21 PDAC samples, so
  one sample moves sensitivity by about 0.05 and the ranges are wide; a difference between two
  models smaller than their ranges is not a real difference.


## Model comparison on BCC

### <span style='text-decoration: underline; text-underline-offset: 5px;'>pdac_vs_all:</span>

| Model | Default: BCC AUC (95% CI) | Tuned: BCC AUC (95% CI) | Change | CEDAR CV AUC default / tuned |
| --- | --- | --- | --- | --- |
| random_forest | 0.895 (0.815 to 0.956) | 0.902 (0.823 to 0.960) | +0.007 | 0.972 / 0.975 |
| lightgbm | 0.847 (0.729 to 0.936) | 0.847 (0.737 to 0.935) | +0.000 | 0.924 / 0.960 |
| xgboost | 0.838 (0.726 to 0.928) | 0.828 (0.716 to 0.917) | -0.010 | 0.926 / 0.949 |

Threshold on BCC (chosen on cedar):

| Model | Version | Threshold | Sensitivity (95% CI) | Specificity (95% CI) | TP (cancer caught) | FN (cancer missed) | TN (correctly cleared) | FP (false alarm) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random_forest | default | 0.35 | 0.667 (0.454 to 0.828) | 0.892 (0.801 to 0.944) | 14 | 7 | 66 | 8 |
| random_forest | tuned | 0.30 | 0.714 (0.500 to 0.862) | 0.878 (0.785 to 0.935) | 15 | 6 | 65 | 9 |
| lightgbm | default | 0.07 | 0.810 (0.600 to 0.923) | 0.716 (0.605 to 0.806) | 17 | 4 | 53 | 21 |
| lightgbm | tuned | 0.06 | 0.714 (0.500 to 0.862) | 0.797 (0.692 to 0.873) | 15 | 6 | 59 | 15 |
| xgboost | default | 0.23 | 0.667 (0.454 to 0.828) | 0.784 (0.677 to 0.862) | 14 | 7 | 58 | 16 |
| xgboost | tuned | 0.18 | 0.619 (0.409 to 0.792) | 0.838 (0.738 to 0.905) | 13 | 8 | 62 | 12 |

### <span style='text-decoration: underline; text-underline-offset: 5px;'>pdac_vs_non_cancer:</span>

| Model | Default: BCC AUC (95% CI) | Tuned: BCC AUC (95% CI) | Change | CEDAR CV AUC default / tuned |
| --- | --- | --- | --- | --- |
| random_forest | 0.929 (0.866 to 0.979) | 0.925 (0.858 to 0.978) | -0.005 | 0.966 / 0.968 |
| lightgbm | 0.876 (0.777 to 0.953) | 0.865 (0.756 to 0.949) | -0.011 | 0.932 / 0.961 |
| xgboost | 0.874 (0.778 to 0.948) | 0.858 (0.750 to 0.939) | -0.016 | 0.935 / 0.952 |

Threshold on BCC (chosen on cedar):

| Model | Version | Threshold | Sensitivity (95% CI) | Specificity (95% CI) | TP (cancer caught) | FN (cancer missed) | TN (correctly cleared) | FP (false alarm) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random_forest | default | 0.30 | 0.857 (0.654 to 0.950) | 0.877 (0.768 to 0.939) | 18 | 3 | 50 | 7 |
| random_forest | tuned | 0.45 | 0.571 (0.365 to 0.755) | 0.947 (0.856 to 0.982) | 12 | 9 | 54 | 3 |
| lightgbm | default | 0.14 | 0.810 (0.600 to 0.923) | 0.772 (0.648 to 0.862) | 17 | 4 | 44 | 13 |
| lightgbm | tuned | 0.14 | 0.714 (0.500 to 0.862) | 0.860 (0.747 to 0.927) | 15 | 6 | 49 | 8 |
| xgboost | default | 0.09 | 0.857 (0.654 to 0.950) | 0.684 (0.555 to 0.790) | 18 | 3 | 39 | 18 |
| xgboost | tuned | 0.13 | 0.762 (0.549 to 0.894) | 0.772 (0.648 to 0.862) | 16 | 5 | 44 | 13 |

### <span style='text-decoration: underline; text-underline-offset: 5px;'>pdac_vs_benign:</span>

| Model | Default: BCC AUC (95% CI) | Tuned: BCC AUC (95% CI) | Change | CEDAR CV AUC default / tuned |
| --- | --- | --- | --- | --- |
| random_forest | 0.925 (0.836 to 0.992) | 0.930 (0.846 to 0.992) | +0.004 | 0.957 / 0.967 |
| lightgbm | 0.899 (0.795 to 0.980) | 0.894 (0.785 to 0.977) | -0.004 | 0.901 / 0.932 |
| xgboost | 0.903 (0.804 to 0.979) | 0.919 (0.831 to 0.983) | +0.017 | 0.902 / 0.920 |

Threshold on BCC (chosen on cedar):

| Model | Version | Threshold | Sensitivity (95% CI) | Specificity (95% CI) | TP (cancer caught) | FN (cancer missed) | TN (correctly cleared) | FP (false alarm) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random_forest | default | 0.40 | 0.857 (0.654 to 0.950) | 0.783 (0.581 to 0.903) | 18 | 3 | 18 | 5 |
| random_forest | tuned | 0.47 | 0.952 (0.773 to 0.992) | 0.739 (0.535 to 0.875) | 20 | 1 | 17 | 6 |
| lightgbm | default | 0.08 | 0.952 (0.773 to 0.992) | 0.435 (0.256 to 0.632) | 20 | 1 | 10 | 13 |
| lightgbm | tuned | 0.03 | 0.952 (0.773 to 0.992) | 0.391 (0.222 to 0.592) | 20 | 1 | 9 | 14 |
| xgboost | default | 0.53 | 0.762 (0.549 to 0.894) | 0.913 (0.732 to 0.976) | 16 | 5 | 21 | 2 |
| xgboost | tuned | 0.44 | 0.810 (0.600 to 0.923) | 0.826 (0.629 to 0.930) | 17 | 4 | 19 | 4 |

BCC AUC: seed-averaged scores of the BCC cohort, never used for training, gene selection or tuning; the interval is a bootstrap 95% CI. CEDAR CV AUC comes from the tuning run; the tuned value is optimistic (best of many trials on the same folds). (defaults kept): no tuning trial beat the default settings on CEDAR, so the tuned run used the defaults. Threshold chosen on cedar: picked on CEDAR out-of-fold scores (fixed genes), locked, then applied once to BCC. Chosen on bcc: picked on part of BCC and tested on the rest, repeated; counts are the mean over the repeats.
