# Configuration

The files in `configs/` hold the defaults. The first three describe the **paper replication**
(raw counts, joint normalization, PDAC vs all, trained on CEDAR, tested on BCC); the last two are
used only when asked for:

| File | Holds | Python class |
|---|---|---|
| `configs/dataset.yaml` | data files, normalization, label column, class map, cohort split | `DatasetConfig` |
| `configs/experiment.yaml` | task, gene-selection cutoffs, SMOTE, seeds, run name | `ExperimentConfig` |
| `configs/model.yaml` | model type and settings (the paper's random forest by default) | `ModelConfig` |
| `configs/models/<name>.yaml` | other models, used with `--model-config <name>` instead of `configs/model.yaml` | `ModelConfig` |
| `configs/search/<type>.yaml` | the settings `scripts/tune_model.py` tunes for one model type, and their ranges (see below) | `SearchSpace` |

A run changes only what it needs. Everything is validated together into one `RunConfig`; unknown
keys, wrong types and impossible combinations stop the run before any run folder is created. The
search space files are not part of `RunConfig`: only the tuning script reads them, and it checks
them on their own.

## Changing settings

```powershell
# one change at a time; the value is read as YAML (null, true, 3, 0.01, [A, B] all work)
uv run python scripts/run_paper_replication.py --set experiment.task=pdac_vs_benign

# several changes, and a name for the run
uv run python scripts/run_paper_replication.py --name frozen_vs_all `
    --set dataset.normalization.mode=frozen `
    --set 'dataset.normalization.reference_cohorts=[CEDAR]'

# many changes you want to keep: a small YAML that holds only the differences
uv run python scripts/run_paper_replication.py --patch my_changes.yaml
```

Rules:

- Keys start with the section: `dataset.`, `experiment.` or `model.`.
- Use single quotes in PowerShell around anything with `[` `]` or `${...}`.
- `null` switches an optional block off (`dataset.normalization=null`). Settings that are not needed
  stay at their default or `null`; nothing has to be deleted from the file.
- Patch files use the same structure as the defaults but list only what changes:

  ```yaml
  experiment:
    n_synthetic_pdac: null
  dataset:
    normalization:
      mode: frozen
      reference_cohorts: [CEDAR]
  ```

- Order of application: defaults, then every `--patch` in order, then every `--set` in order.
- The run name: `--name`, or `--set experiment.name=...`, or (when something changed) the default
  name plus 8 characters derived from the settings, so the same settings always get the same name.

## Every run saves its settings

`runs/<timestamp>_<name>/resolved_config.yaml` is the complete configuration of that run. Repeat the
run exactly with `--patch runs/<folder>/resolved_config.yaml`.

## Recipes

These are checked by `tests/test_run_config.py`, so they cannot silently go stale.

| Goal | Changes |
|---|---|
| Paper's shipped, already normalized matrix | `dataset.matrix.path=${PDAC_DATA_ROOT}/normalized_pdac_genecount.csv` and `dataset.normalization=null` |
| Frozen normalization fitted on CEDAR | `dataset.normalization.mode=frozen` and `dataset.normalization.reference_cohorts=[CEDAR]` |
| Our own NMF factors | `dataset.normalization.factors=${PDAC_DATA_ROOT}/our_updated_factors.csv` |
| SMOTE balances exactly | `experiment.n_synthetic_pdac=null` |
| Another task | `experiment.task=pdac_vs_benign` (or `pdac_vs_non_cancer`) |
| Normalizer fitted on both cohorts, genes and model from CEDAR only | frozen mode with `reference_cohorts=[CEDAR, BCC]` (the split stays CEDAR/BCC) |
| Final model on every sample (`train_model.py` only) | frozen mode with `reference_cohorts=[CEDAR, BCC]`, `dataset.split.train_cohorts=[CEDAR, BCC]`, `dataset.split.validation_cohorts=[]` |

## Search spaces for tuning

There is one file per model type: `configs/search/random_forest.yaml`,
`configs/search/lightgbm.yaml` and `configs/search/xgboost.yaml`. `scripts/tune_model.py` reads the
file of the model the run uses (the random forest, or the one picked with `--model-config`);
`--search-space FILE` uses another file instead. Settings not listed in the file are not tuned and
keep their value from the model config.

```yaml
model: lightgbm            # must match the model type of the run
params:
  n_estimators:     {type: int, low: 50, high: 400}
  learning_rate:    {type: float, low: 0.01, high: 0.3, log: true}
  num_leaves:       {type: int, low: 3, high: 15}
  colsample_bytree: {type: float, low: 0.5, high: 1.0}
  reg_lambda:       {type: float, low: 0.001, high: 10, log: true}
```

Each setting has a type:

| Type | Needs | Optional |
|---|---|---|
| int | low and high (whole numbers) | step, log |
| float | low and high | step or log (not both) |
| categorical | choices (a list) | nothing |

Use log for settings whose useful values span several orders of magnitude, such as the learning
rate and regularization strengths: every tripling of the value then gets the same share of trials,
so small values are explored as well as large ones. Counts such as depth or number of trees use a
plain range.

The file is checked by `tuning.load_search_space` before any training. A setting the model does not
have, a range the model would reject (for example a negative learning rate), low not below high, or
log with low at or below 0 stops the run with a message naming the problem.
`tests/test_tuning.py` fails if a model type in the registry has no search space file.

To change what is tuned, edit the file; no code changes are needed. The tuning run writes
`tuned_model.json`, which later runs take with `--patch` (see `docs/code/script_options.md`). If the
best trials in its `trials.csv` sit at the edge of a range, widen that range and tune again.
