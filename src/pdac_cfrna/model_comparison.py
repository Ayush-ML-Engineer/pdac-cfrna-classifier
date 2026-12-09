"""Compare models across tasks, with default and tuned settings, on the validation cohort.

Every run of the comparison has a name built by `experiment_name`, so its role is clear from the
run folder alone:

    tune-<task>-<model>               tuning run (scripts/tune_model.py), CEDAR only
    compare-<task>-<model>-default    evaluation run with the model's default settings
    compare-<task>-<model>-tuned      evaluation run with the settings of the tuning run above
    threshold-on_<where>-<task>-<model>-<version>
                                      threshold run (scripts/select_threshold.py) of that model;
                                      <where> is cedar (threshold from CEDAR out-of-fold scores,
                                      locked, then applied once to BCC) or bcc (chosen on part of
                                      BCC, tested on the rest, repeated)

Evaluation runs are scripts/run_paper_replication.py runs: trained on CEDAR, scored on BCC.
`comparison_table` reads the newest successful run of each name and builds one row per
task, model and version; `summary_markdown` turns that into one small table per task.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

TASKS = ("pdac_vs_all", "pdac_vs_non_cancer", "pdac_vs_benign")
MODELS = ("random_forest", "lightgbm", "xgboost")
VERSIONS = ("default", "tuned")
THRESHOLD_ON = ("cedar", "bcc")

COLUMNS = [
    "task",
    "model",
    "version",
    "genes",
    "bcc_auc",
    "ci_low",
    "ci_high",
    "mean_seed_auc",
    "std_seed_auc",
    "cedar_cv_auc",
    "kept_default",
    "threshold_on",
    "threshold",
    "sensitivity",
    "sens_low",
    "sens_high",
    "specificity",
    "spec_low",
    "spec_high",
    "tp",
    "fn",
    "tn",
    "fp",
    "run_folder",
    "tune_folder",
    "threshold_folder",
]


def tune_name(task: str, model: str) -> str:
    """Experiment name of the tuning run of one model on one task."""
    return f"tune-{task}-{model}"


def experiment_name(task: str, model: str, version: str) -> str:
    """Experiment name of the evaluation run of one model, task and version."""
    if version not in VERSIONS:
        raise ValueError(f"version must be one of {VERSIONS}, not {version!r}")
    return f"compare-{task}-{model}-{version}"


def threshold_name(where: str, task: str, model: str, version: str) -> str:
    """Experiment name of the threshold run of one model, task and version."""
    if where not in THRESHOLD_ON:
        raise ValueError(f"where must be one of {THRESHOLD_ON}, not {where!r}")
    if version not in VERSIONS:
        raise ValueError(f"version must be one of {VERSIONS}, not {version!r}")
    return f"threshold-on_{where}-{task}-{model}-{version}"


def threshold_results(results: dict[str, Any]) -> dict[str, Any]:
    """Threshold, sensitivity, specificity (with 95% CI) and confusion counts on BCC.

    From a select_threshold.py run: with --choose-on train, the locked threshold applied once
    to BCC (whole-number counts); with --choose-on validation, the held-out estimate (counts are
    the mean over the repeats, the CI is a Wilson interval on the rounded counts).
    """
    from pdac_cfrna.thresholds import wilson_interval

    if "validation" in results:  # --choose-on train
        block = results["validation"]
        counts, rates = block["counts"], block["rates"]
        sens, spec = rates["sensitivity"], rates["specificity"]
        threshold = results.get("threshold")
    elif "validation_cv" in results:  # --choose-on validation
        block = results["validation_cv"]
        counts = block["counts"]
        n_pos, n_neg = counts["tp"] + counts["fn"], counts["tn"] + counts["fp"]
        sens = [block["sensitivity"], *wilson_interval(round(counts["tp"]), round(n_pos))]
        spec = [block["specificity"], *wilson_interval(round(counts["tn"]), round(n_neg))]
        threshold = block.get("threshold_median")
    else:
        return {}
    return {
        "threshold": threshold,
        "sensitivity": sens[0],
        "sens_low": sens[1],
        "sens_high": sens[2],
        "specificity": spec[0],
        "spec_low": spec[1],
        "spec_high": spec[2],
        **{k: counts[k] for k in ("tp", "fn", "tn", "fp")},
    }


def _read_meta(folder: Path) -> dict[str, Any] | None:
    path = folder / "run_metadata.json"
    if not path.is_file():
        return None
    meta: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return meta


def latest_successful_run(runs_root: str | Path, name: str) -> Path | None:
    """The newest run folder of this experiment name that finished successfully, or None.

    Folder names start with a timestamp, so the last one in sorted order is the newest.
    """
    found = None
    for folder in sorted(Path(runs_root).glob(f"*_{name}*")):
        meta = _read_meta(folder)
        if meta and meta.get("experiment_name") == name and meta.get("status") == "success":
            found = folder
    return found


def _tune_folder_used(meta: dict[str, Any], runs_root: Path, task: str, model: str) -> Path | None:
    """The tuning run whose tuned_model.json this evaluation run was patched with.

    Taken from the saved command line when it names a run folder; otherwise the newest
    successful tuning run of the same task and model.
    """
    command = str(meta.get("command", ""))
    for folder in sorted(runs_root.glob(f"*_{tune_name(task, model)}*")):
        if folder.name in command:
            return folder
    return latest_successful_run(runs_root, tune_name(task, model))


def comparison_table(
    runs_root: str | Path,
    tasks: tuple[str, ...] = TASKS,
    models: tuple[str, ...] = MODELS,
    threshold_on: str = "cedar",
) -> pd.DataFrame:
    """One row per task, model and version; missing runs give a row with empty numbers.

    bcc_auc is the AUC of the seed-averaged scores on BCC, with its bootstrap interval
    (ci_low, ci_high). cedar_cv_auc is the cross-validated AUC on CEDAR from the tuning run
    (default settings for the default row, best settings for the tuned row); it is optimistic
    for the tuned row and is shown only to compare with bcc_auc. The threshold columns come
    from the threshold run named by `threshold_name(threshold_on, ...)`.

    Raises:
        ValueError: a run's model type does not match the model in its name.
    """
    root = Path(runs_root)
    rows = []
    for task in tasks:
        for model in models:
            tune_dir = latest_successful_run(root, tune_name(task, model))
            for version in VERSIONS:
                row: dict[str, Any] = dict.fromkeys(COLUMNS)
                row.update(task=task, model=model, version=version, threshold_on=threshold_on)
                thr_dir = latest_successful_run(
                    root, threshold_name(threshold_on, task, model, version)
                )
                if thr_dir is not None:
                    thr_results = (_read_meta(thr_dir) or {}).get("results", {})
                    row.update(threshold_results(thr_results), threshold_folder=thr_dir.name)
                run_dir = latest_successful_run(root, experiment_name(task, model, version))
                if run_dir is not None:
                    meta = _read_meta(run_dir) or {}
                    model_type = meta.get("config", {}).get("model", {}).get("type")
                    if model_type not in (None, model):
                        raise ValueError(f"{run_dir.name}: model type {model_type!r} != {model!r}")
                    results = meta.get("results", {})
                    row.update(
                        genes=results.get("n_genes"),
                        bcc_auc=results.get("seed_averaged_auc"),
                        ci_low=results.get("seed_averaged_ci_low"),
                        ci_high=results.get("seed_averaged_ci_high"),
                        mean_seed_auc=results.get("mean_auc"),
                        std_seed_auc=results.get("std_auc"),
                        run_folder=run_dir.name,
                    )
                    if version == "tuned":
                        tune_dir = _tune_folder_used(meta, root, task, model) or tune_dir
                if tune_dir is not None:
                    tune_results = (_read_meta(tune_dir) or {}).get("results", {})
                    key = "default_cv_auc" if version == "default" else "tuned_cv_auc"
                    row.update(
                        cedar_cv_auc=tune_results.get(key),
                        kept_default=bool(tune_results.get("kept_default", False)),
                        tune_folder=tune_dir.name,
                    )
                rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


def _num(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "not run"
    return f"{float(value):.3f}"  # type: ignore[arg-type]


def _auc_with_ci(row: pd.Series) -> str:
    if row["bcc_auc"] is None or pd.isna(row["bcc_auc"]):
        return "not run"
    return f"{row['bcc_auc']:.3f} ({row['ci_low']:.3f} to {row['ci_high']:.3f})"


def _rate(row: pd.Series, name: str, short: str) -> str:
    return f"{row[name]:.3f} ({row[short + '_low']:.3f} to {row[short + '_high']:.3f})"


def _count(value: object) -> str:
    number = float(value)  # type: ignore[arg-type]
    return str(int(number)) if number.is_integer() else f"{number:.1f}"


HOW_TO_READ = (
    '## <span style="text-decoration: underline; text-underline-offset: 5px;">'
    "Note:</span> "
    '<span style="font-weight: normal;">'
    "How to read the threshold tables</span>\n\n"
    "Each model gives every BCC sample a score from 0 to 1. Samples at or above the threshold are\n"
    'called PDAC; samples below it are called "not PDAC". Comparing that call with the true\n'
    "diagnosis puts every sample in one of four boxes:\n\n"
    "| | Model says PDAC | Model says not PDAC |\n"
    "| --- | --- | --- |\n"
    "| **Has PDAC** | **TP** (true positive): cancer caught "
    "| **FN** (false negative): cancer missed |\n"
    "| **No PDAC** | **FP** (false positive): false alarm "
    "| **TN** (true negative): correctly cleared |\n\n"
    "- **Sensitivity** = TP / (TP + FN): of the people who have PDAC, "
    "the share the model catches.\n"
    "  0.81 means 81 of every 100 cancers are found and 19 are missed.\n"
    "- **Specificity** = TN / (TN + FP): of the people without PDAC, "
    "the share the model correctly\n"
    "  clears. 0.78 means 78 of every 100 are cleared and 22 get a false alarm.\n"
    "- **Threshold**: lowering it catches more cancers (higher sensitivity) but raises more false\n"
    "  alarms (lower specificity); raising it does the opposite. It is chosen with the F2 rule,\n"
    "  which counts a missed cancer as twice as bad as a false alarm.\n"
    '- **Who counts as "not PDAC"** depends on the task: everyone else '
    "(healthy, benign pancreas\n"
    "  disease and other cancers) for pdac_vs_all, people without cancer "
    "for pdac_vs_non_cancer, and\n"
    "  people with benign pancreas disease for pdac_vs_benign.\n"
    "- **The 95% CI** is the range the true value plausibly lies in. "
    "BCC has only 21 PDAC samples, so\n"
    "  one sample moves sensitivity by about 0.05 and the ranges are wide; "
    "a difference between two\n"
    "  models smaller than their ranges is not a real difference.\n"
)


def summary_markdown(table: pd.DataFrame) -> str:
    """One markdown table per task: model, default and tuned BCC AUC, and the change."""
    parts = []
    for task, task_rows in table.groupby("task", sort=False):
        lines = [
            "### <span style='text-decoration: underline; text-underline-offset: 5px;'>"
            f"{task}:</span>",
            "",
            "| Model | Default: BCC AUC (95% CI) | Tuned: BCC AUC (95% CI) | Change | "
            "CEDAR CV AUC default / tuned |",
            "| --- | --- | --- | --- | --- |",
        ]
        for model, rows in task_rows.groupby("model", sort=False):
            default = rows[rows["version"] == "default"].iloc[0]
            tuned = rows[rows["version"] == "tuned"].iloc[0]
            both = pd.notna(default["bcc_auc"]) and pd.notna(tuned["bcc_auc"])
            change = f"{tuned['bcc_auc'] - default['bcc_auc']:+.3f}" if both else ""
            cv = f"{_num(default['cedar_cv_auc'])} / {_num(tuned['cedar_cv_auc'])}"
            tuned_cell = _auc_with_ci(tuned)
            if pd.notna(tuned["kept_default"]) and bool(tuned["kept_default"]):
                tuned_cell += " (defaults kept)"
            lines.append(f"| {model} | {_auc_with_ci(default)} | {tuned_cell} | {change} | {cv} |")
        lines += [
            "",
            f"Threshold on BCC (chosen on {task_rows['threshold_on'].iloc[0]}):",
            "",
            "| Model | Version | Threshold | Sensitivity (95% CI) | Specificity (95% CI) | "
            "TP (cancer caught) | FN (cancer missed) | "
            "TN (correctly cleared) | FP (false alarm) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for _, r in task_rows.iterrows():
            if r["sensitivity"] is None or pd.isna(r["sensitivity"]):
                lines.append(f"| {r['model']} | {r['version']} | not run | | | | | | |")
                continue
            counts = " | ".join(_count(r[k]) for k in ("tp", "fn", "tn", "fp"))
            lines.append(
                f"| {r['model']} | {r['version']} | {r['threshold']:.2f} | "
                f"{_rate(r, 'sensitivity', 'sens')} | {_rate(r, 'specificity', 'spec')} | "
                f"{counts} |"
            )
        parts.append("\n".join(lines))
    note = (
        "BCC AUC: seed-averaged scores of the BCC cohort, never used for training, gene "
        "selection or tuning; the interval is a bootstrap 95% CI. CEDAR CV AUC comes from the "
        "tuning run; the tuned value is optimistic (best of many trials on the same folds). "
        "(defaults kept): no tuning trial beat the default settings on CEDAR, so the tuned run "
        "used the defaults. Threshold chosen on cedar: picked on CEDAR out-of-fold scores (fixed "
        "genes), locked, then applied once to BCC. Chosen on bcc: picked on part of BCC and "
        "tested on the rest, repeated; counts are the mean over the repeats."
    )

    return (
        HOW_TO_READ
        + "\n\n## Model comparison on BCC\n\n"
        + "\n\n".join(parts)
        + "\n\n"
        + note
        + "\n\n"
    )
