# Configuration

Three files hold the defaults. They describe the **paper replication** (raw counts, joint
normalization, PDAC vs all, trained on CEDAR, tested on BCC):

| File | Holds | Python class |
|---|---|---|
| `configs/dataset.yaml` | data files, normalization, label column, class map, cohort split | `DatasetConfig` |
| `configs/experiment.yaml` | task, gene-selection cutoffs, SMOTE, seeds, run name | `ExperimentConfig` |
| `configs/model.yaml` | model type and settings (the paper's random forest by default) | `ModelConfig` |
| `configs/models/<name>.yaml` | other models, used with `--model-config <name>` instead of `configs/model.yaml` | `ModelConfig` |

A run changes only what it needs. Everything is validated together into one `RunConfig`; unknown
keys, wrong types and impossible combinations stop the run before any run folder is created.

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
