import json
from pathlib import Path

import pytest

from pdac_cfrna.model_comparison import (
    comparison_table,
    experiment_name,
    latest_successful_run,
    summary_markdown,
    threshold_name,
    threshold_results,
    tune_name,
)


def _run(root: Path, stamp: str, name: str, status: str = "success", **meta) -> Path:
    folder = root / f"{stamp}_{name}"
    folder.mkdir(parents=True)
    body = {"experiment_name": name, "status": status, **meta}
    (folder / "run_metadata.json").write_text(json.dumps(body), encoding="utf-8")
    return folder


def _eval(auc: float, model: str = "lightgbm") -> dict:
    return {
        "config": {"model": {"type": model}},
        "results": {
            "n_genes": 36,
            "seed_averaged_auc": auc,
            "seed_averaged_ci_low": auc - 0.06,
            "seed_averaged_ci_high": auc + 0.04,
            "mean_auc": auc - 0.01,
            "std_auc": 0.01,
        },
    }


def test_names_say_task_model_and_version():
    assert tune_name("pdac_vs_all", "xgboost") == "tune-pdac_vs_all-xgboost"
    assert experiment_name("pdac_vs_benign", "lightgbm", "tuned") == (
        "compare-pdac_vs_benign-lightgbm-tuned"
    )
    with pytest.raises(ValueError, match="version"):
        experiment_name("pdac_vs_all", "lightgbm", "best")


def test_latest_successful_run_skips_failed_and_other_names(tmp_path):
    name = experiment_name("pdac_vs_all", "lightgbm", "default")
    old = _run(tmp_path, "2026-12-01_100000", name)
    _run(tmp_path, "2026-12-01_110000", name, status="failed")
    _run(tmp_path, "2026-12-01_120000", name + "x")
    assert latest_successful_run(tmp_path, name) == old
    assert latest_successful_run(tmp_path, "missing") is None


def test_table_fills_rows_and_marks_missing_runs(tmp_path):
    task, model = "pdac_vs_all", "lightgbm"
    tune = _run(
        tmp_path,
        "2026-12-01_090000",
        tune_name(task, model),
        results={"default_cv_auc": 0.80, "tuned_cv_auc": 0.88},
    )
    _run(tmp_path, "2026-12-01_100000", experiment_name(task, model, "default"), **_eval(0.85))
    _run(
        tmp_path,
        "2026-12-01_110000",
        experiment_name(task, model, "tuned"),
        command=f"scripts/run_paper_replication.py --patch runs/{tune.name}/tuned_model.json",
        **_eval(0.87),
    )
    table = comparison_table(tmp_path, tasks=(task,), models=(model, "xgboost"))
    assert len(table) == 4
    lgb = table[table["model"] == model].set_index("version")
    assert lgb.loc["default", "bcc_auc"] == 0.85
    assert lgb.loc["tuned", "bcc_auc"] == 0.87
    assert lgb.loc["default", "cedar_cv_auc"] == 0.80
    assert lgb.loc["tuned", "cedar_cv_auc"] == 0.88
    assert lgb.loc["tuned", "tune_folder"] == tune.name
    assert table[table["model"] == "xgboost"]["run_folder"].isna().all()

    text = summary_markdown(table)
    assert "### pdac_vs_all" in text
    assert "| lightgbm | 0.850 (0.790 to 0.890) | 0.870 (0.810 to 0.910) | +0.020 |" in text
    assert "| xgboost | not run | not run |  |" in text


def test_a_run_of_the_wrong_model_type_is_an_error(tmp_path):
    name = experiment_name("pdac_vs_all", "lightgbm", "default")
    _run(tmp_path, "2026-12-01_100000", name, **_eval(0.85, model="xgboost"))
    with pytest.raises(ValueError, match="model type"):
        comparison_table(tmp_path, tasks=("pdac_vs_all",), models=("lightgbm",))


def test_a_tuning_run_that_kept_the_defaults_is_marked(tmp_path):
    task, model = "pdac_vs_all", "random_forest"
    results = {"default_cv_auc": 0.9, "tuned_cv_auc": 0.9, "kept_default": True}
    _run(tmp_path, "2026-12-01_090000", tune_name(task, model), results=results)
    for version in ("default", "tuned"):
        name = experiment_name(task, model, version)
        _run(tmp_path, "2026-12-01_10000" + version[0], name, **_eval(0.89, model))
    text = summary_markdown(comparison_table(tmp_path, tasks=(task,), models=(model,)))
    row = next(line for line in text.splitlines() if line.startswith("| random_forest |"))
    assert "(defaults kept)" in row


def test_threshold_names_say_where_task_model_and_version():
    assert threshold_name("cedar", "pdac_vs_all", "xgboost", "tuned") == (
        "threshold-on_cedar-pdac_vs_all-xgboost-tuned"
    )
    with pytest.raises(ValueError, match="where"):
        threshold_name("both", "pdac_vs_all", "xgboost", "tuned")


def _cedar_threshold_results() -> dict:
    return {
        "choose_on": "train",
        "threshold": 0.28,
        "validation": {
            "counts": {"tp": 17, "fn": 4, "tn": 58, "fp": 16},
            "rates": {
                "sensitivity": [0.81, 0.60, 0.92],
                "specificity": [0.784, 0.67, 0.86],
            },
        },
    }


def test_threshold_results_from_a_cedar_threshold_run():
    out = threshold_results(_cedar_threshold_results())
    assert out["threshold"] == 0.28
    assert (out["sensitivity"], out["sens_low"], out["sens_high"]) == (0.81, 0.60, 0.92)
    assert out["specificity"] == 0.784
    assert (out["tp"], out["fn"], out["tn"], out["fp"]) == (17, 4, 58, 16)


def test_threshold_results_from_a_bcc_threshold_run():
    results = {
        "choose_on": "validation",
        "threshold": 0.3,
        "validation_cv": {
            "threshold_median": 0.25,
            "sensitivity": 0.84,
            "specificity": 0.786,
            "counts": {"tp": 17.6, "fn": 3.4, "tn": 58.2, "fp": 15.8},
        },
    }
    out = threshold_results(results)
    assert out["threshold"] == 0.25
    assert out["sensitivity"] == 0.84
    assert 0 < out["sens_low"] < 0.84 < out["sens_high"] < 1
    assert out["tp"] == 17.6
    assert threshold_results({}) == {}


def test_table_and_summary_show_the_threshold_and_confusion_counts(tmp_path):
    task, model = "pdac_vs_all", "lightgbm"
    name = threshold_name("cedar", task, model, "default")
    folder = _run(tmp_path, "2026-12-01_120000", name, results=_cedar_threshold_results())
    table = comparison_table(tmp_path, tasks=(task,), models=(model,))
    row = table.set_index("version").loc["default"]
    assert row["threshold_folder"] == folder.name
    assert row["tp"] == 17
    text = summary_markdown(table)
    assert "| lightgbm | default | 0.28 | 0.810 (0.600 to 0.920) | " in text
    assert "| 17 | 4 | 58 | 16 |" in text
    assert "| lightgbm | tuned | not run |" in text
    other = comparison_table(tmp_path, tasks=(task,), models=(model,), threshold_on="bcc")
    assert other["threshold_folder"].isna().all()


def test_summary_explains_the_confusion_matrix():
    table = comparison_table(Path("does-not-exist"), tasks=("pdac_vs_all",), models=("lightgbm",))
    text = summary_markdown(table)
    assert "How to read the threshold tables" in text
    for term in ("**TP**", "**FN**", "**FP**", "**TN**", "**Sensitivity**", "**Specificity**"):
        assert term in text
