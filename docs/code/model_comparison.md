# Trying different models

The pipeline is the same for every model: log1p, SMOTE, then a classifier. Only the classifier
changes, and it is chosen with one option, `--model-config`. Models are registered in
`classifiers.CLASSIFIERS`; each has a settings file in `configs/models/`.

| Model | Settings file | `--model-config` |
| --- | --- | --- |
| Random forest (paper, the default) | `configs/model.yaml` | leave the option out |
| LightGBM | `configs/models/lightgbm.yaml` | `lightgbm` |
| XGBoost | `configs/models/xgboost.yaml` | `xgboost` |

To add a model, see recipe 3 of [how_to_change.md](how_to_change.md). One-time install of the
libraries (they are only imported when their model is used): `uv add lightgbm xgboost`.

## What to run for one model

Three runs give everything: the AUC over seeds, a saved model, and the threshold with the
confusion matrices. Use frozen normalization with CEDAR as the reference for all of them, and the
same names pattern, so models can be compared. In cmd.exe, one line each, for LightGBM:

```
uv run python scripts/run_paper_replication.py --name lightgbm_all --model-config lightgbm --set dataset.normalization.mode=frozen --set dataset.normalization.reference_cohorts=[CEDAR]
uv run python scripts/select_threshold.py --name lightgbm_all_threshold --model-config lightgbm --set dataset.normalization.mode=frozen --set dataset.normalization.reference_cohorts=[CEDAR]
uv run python scripts/train_model.py --name lightgbm_all_model --model-config lightgbm --set dataset.normalization.mode=frozen --set dataset.normalization.reference_cohorts=[CEDAR]
```

For XGBoost replace `lightgbm` by `xgboost` everywhere. For another task add
`--set experiment.task=pdac_vs_benign` (the genes stay the 36 of `pdac_vs_all`; see
[script_options.md](script_options.md)).

| Run | What it gives | Where |
| --- | --- | --- |
| `scripts/run_paper_replication.py` | AUC over the seeds with bootstrap interval, the selected genes, scores of every BCC sample | `run_metadata.json`, `test_scores.csv`, `de_genes.csv` in the run folder |
| `scripts/select_threshold.py` | the chosen threshold, confusion matrix (tuned and held-out), PR curve | `threshold.json`, `confusion_matrices.png`, `pr_curves.png` |
| `scripts/train_model.py` | a saved model for `scripts/predict.py` | `model.joblib`, `model.json` |

Predictions with labels for new data: `scripts/predict.py --model runs\<model run>\model.joblib
--counts RAW.csv --out SCORES.csv --threshold-file runs\<threshold run>\threshold.json`, with the
threshold run of the same model.

## Comparing models

- `scripts/summarize_runs.py` lists the newest replication run of every name, with a `model`
  column, the AUC over seeds and the bootstrap interval.
- The confusion matrices and the honest sensitivity and specificity are in each model's
  `threshold.json` (`validation_cv`).

## Keeping the comparison fair

- Same task, same normalization settings, same genes, same seeds and same SMOTE setting for every
  model. Change one thing at a time.
- BCC has 21 PDAC samples, so AUC differences of about 0.06 or less are within noise
  (the bootstrap interval says how much). Do not pick a winner from a difference inside the
  interval.
- Do not tune hyperparameters by looking at BCC results and then report BCC; that leaks it into
  the model. The shipped LightGBM and XGBoost settings are untuned starting values. Tune on CEDAR
  or keep them.
- Every model gets its own threshold run. Scores of a boosted model are often closer to 0 and 1
  than those of a random forest, so a threshold does not carry over from one model to another.
- The saved model of `scripts/train_model.py` is one seed. The AUC of the replication run is the
  mean over seeds, so the two can differ a little.
