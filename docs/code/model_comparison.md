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

## Tuning a model

Comparing an untuned model with the paper's random forest is not fair, so every model, the random
forest included, goes through the same tuning procedure before it is compared:

```
uv run python scripts/tune_model.py --name tune_lightgbm --model-config lightgbm --set dataset.normalization.mode=frozen --set dataset.normalization.reference_cohorts=[CEDAR]
```

- What is searched is in `configs/search/<type>.yaml` (one file per model type: the settings and
  their ranges). Settings not listed keep the value of the model config. No code changes per
  model; `tuning.tune` is generic.
- Only CEDAR is used: the 36 genes are selected on it and each trial is scored with repeated
  stratified CV on it (5 folds x 3 repeats, the same folds for every trial). BCC is untouched.
- The untuned settings are scored on the same folds, so the printout shows default vs tuned.
- The run folder holds `tuned_model.json` (the tuned model config) and `trials.csv`.

Use the tuned settings in any later run with `--patch`; the type is in the file, so
`--model-config` is not needed:

```
uv run python scripts/run_paper_replication.py --name lightgbm_tuned_all --patch runs\<tune run>\tuned_model.json --set dataset.normalization.mode=frozen --set dataset.normalization.reference_cohorts=[CEDAR]
```

Then run `scripts/select_threshold.py` and `scripts/train_model.py` with the same `--patch`.

Reading the tuning numbers:
- The tuned CV AUC is optimistic: it is the best of many tries on the same folds. Compare models
  on BCC (the replication and threshold runs), not on the tuning CV.
- With about 20 PDAC samples in CEDAR the CV AUC varies by about 0.05 between folds. A tuned score
  only slightly above the default means tuning did not help.
- Keep search spaces small (4 to 6 settings) and the trial count moderate (about 50). A large
  search on a small dataset finds settings that fit the noise of the folds.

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

## The comparison table (every model, default and tuned, every task)

Two commands, run from the repo root:

```
uv run python scripts/run_model_comparison.py
uv run python scripts/make_model_comparison_table.py
```

The first makes every run the table needs; the second reads them and writes
`reports/model_comparison.md` (per task: an AUC table and a threshold table with sensitivity,
specificity and the confusion counts), `reports/model_comparison.csv` (every number, with the
run folder it came from) and one confusion matrix figure per task, model and version in
`reports/confusion_matrices/`. The table can be built at any time: runs that do not
exist yet show "not run".

For each task and model the first command makes five runs. Their names come from
`model_comparison.tune_name`, `model_comparison.experiment_name` and
`model_comparison.threshold_name`:

| Run name | Script | What it is |
| --- | --- | --- |
| `tune-<task>-<model>` | `scripts/tune_model.py` | tuning on CEDAR only, gives `tuned_model.json` |
| `compare-<task>-<model>-default` | `scripts/run_paper_replication.py` | default settings, trained on CEDAR, scored on BCC |
| `compare-<task>-<model>-tuned` | `scripts/run_paper_replication.py` | the same, patched with that `tuned_model.json` |
| `threshold-on_cedar-<task>-<model>-default` and `-tuned` | `scripts/select_threshold.py` | threshold and confusion matrix on BCC for each version |

Where the threshold is chosen is set with the threshold option of both commands (the same value
for both):

- cedar (the default): on CEDAR out-of-fold scores with the fixed genes, locked, then applied
  once to BCC. BCC plays no part in choosing it, so the BCC counts are whole numbers from one
  honest test. The fixed genes were chosen on all of CEDAR, which makes the out-of-fold scores a
  little optimistic; that only moves where the threshold lands.
- bcc: chosen on part of BCC and tested on the rest, repeated 20 times. Counts are the mean of
  the repeats, so they have decimals; the run names start with `threshold-on_bcc-`.

All of them use frozen normalization with CEDAR as the reference and the fixed 36 genes chosen
with the `pdac_vs_all` labels. A name that already has a successful run is skipped, so after a
crash the same command continues where it stopped; `--rerun` redoes everything, `--dry-run`
prints the commands only, `--tasks` / `--models` / `--trials` narrow or change the work.

If no tuning trial beats the default settings on CEDAR, `tuned_model.json` holds the defaults and
the table marks the tuned cell "(defaults kept)".
