"""Make every run the model comparison table needs: tuning, then default and tuned evaluation.

Run from the repo root (cmd.exe, one line):
    uv run python scripts/run_model_comparison.py
    uv run python scripts/run_model_comparison.py --dry-run          (only print the commands)
    uv run python scripts/run_model_comparison.py --tasks pdac_vs_all --models lightgbm

For every task and model, five runs (names from pdac_cfrna.model_comparison):
    tune-<task>-<model>               scripts/tune_model.py on CEDAR
    compare-<task>-<model>-default    scripts/run_paper_replication.py, default settings
    compare-<task>-<model>-tuned      the same, patched with the tuning run's tuned_model.json
    threshold-on_<where>-<task>-<model>-default / -tuned
                                      scripts/select_threshold.py for both versions:
                                      sensitivity, specificity and confusion matrix on BCC

--threshold-on cedar (default): the threshold is chosen on CEDAR out-of-fold scores with the
fixed genes, locked, and applied once to BCC (BCC is not used to choose it).
--threshold-on bcc: chosen on part of BCC and tested on the rest, repeated (honest estimate,
counts are averages).

All runs use frozen normalization with CEDAR as the reference and the fixed 36 genes chosen
with the pdac_vs_all labels (experiment gene_selection_task stays pdac_vs_all). A run whose name
already has a successful run folder is skipped, so after a crash just run the command again.
Use --rerun to redo everything. Then build the table with scripts/make_model_comparison_table.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from pdac_cfrna.config import REPO_ROOT
from pdac_cfrna.model_comparison import (
    MODELS,
    TASKS,
    THRESHOLD_ON,
    VERSIONS,
    experiment_name,
    latest_successful_run,
    threshold_name,
    tune_name,
)
from pdac_cfrna.runs import RUNS_ROOT

COMMON = [
    "--set",
    "dataset.normalization.mode=frozen",
    "--set",
    "dataset.normalization.reference_cohorts=[CEDAR]",
]


def model_flags(model: str) -> list[str]:
    """The random forest is the default model (configs/model.yaml); others have a preset file."""
    return [] if model == "random_forest" else ["--model-config", model]


def threshold_flags(where: str, rule: str) -> list[str]:
    if where == "cedar":
        return ["--choose-on", "train", "--gene-selection", "fixed", "--rule", rule]
    return ["--choose-on", "validation", "--rule", rule]


def run(script: str, name: str, extra: list[str], dry_run: bool) -> None:
    cmd = [sys.executable, f"scripts/{script}", "--name", name, *extra, *COMMON]
    print(">", subprocess.list2cmdline(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--trials", type=int, default=50, help="tuning trials (default 50)")
    parser.add_argument(
        "--threshold-on",
        choices=THRESHOLD_ON,
        default="cedar",
        help="where the threshold is chosen (default cedar, see above)",
    )
    parser.add_argument(
        "--rule",
        choices=["fbeta", "sensitivity", "youden"],
        default="fbeta",
        help="threshold rule of select_threshold.py (default fbeta)",
    )
    parser.add_argument("--rerun", action="store_true", help="redo runs that already succeeded")
    parser.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    args = parser.parse_args()

    def done(name: str) -> bool:
        if args.rerun or latest_successful_run(RUNS_ROOT, name) is None:
            return False
        print(f"  skip {name}: already has a successful run")
        return True

    for task in args.tasks:
        for model in args.models:
            task_flags = ["--set", f"experiment.task={task}"]
            flags = model_flags(model) + task_flags

            tune = tune_name(task, model)
            if not done(tune):
                run("tune_model.py", tune, [*flags, "--trials", str(args.trials)], args.dry_run)

            default = experiment_name(task, model, "default")
            if not done(default):
                run("run_paper_replication.py", default, flags, args.dry_run)

            tune_dir = latest_successful_run(RUNS_ROOT, tune)
            if tune_dir is None:
                if not args.dry_run:
                    raise SystemExit(f"no successful run of {tune}; cannot run the tuned model")
                patch = f"runs/<{tune} run>/tuned_model.json"
            else:
                patch = str(tune_dir / "tuned_model.json")
            tuned_flags = [*task_flags, "--patch", patch]

            tuned = experiment_name(task, model, "tuned")
            if not done(tuned):
                run("run_paper_replication.py", tuned, tuned_flags, args.dry_run)

            for version in VERSIONS:
                name = threshold_name(args.threshold_on, task, model, version)
                if not done(name):
                    version_flags = flags if version == "default" else tuned_flags
                    extra = [*version_flags, *threshold_flags(args.threshold_on, args.rule)]
                    run("select_threshold.py", name, extra, args.dry_run)

    print(
        "Done. Build the table with: uv run python scripts/make_model_comparison_table.py"
        + ("" if args.threshold_on == "cedar" else " --threshold-on bcc")
    )


if __name__ == "__main__":
    main()
