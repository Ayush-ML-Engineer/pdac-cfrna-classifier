"""Build the model comparison table: every model, default and tuned, for every task, on BCC.

Run from the repo root (one line):
    uv run python scripts/make_model_comparison_table.py
    uv run python scripts/make_model_comparison_table.py --threshold-on bcc

It reads the newest successful run of each name made by scripts/run_model_comparison.py
(tune-..., compare-...-default/-tuned, threshold-on_<where>-...-default/-tuned) and writes:
    reports/model_comparison.md    per task: AUC table and threshold table, for the presentation
    reports/model_comparison.csv   every number and the run folder each one comes from
    reports/confusion_matrices/<task>-<model>-<version>.png
                                   the confusion matrix figure of every threshold run
Runs that do not exist yet show "not run", so the table can be built at any time.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from pdac_cfrna.config import REPO_ROOT
from pdac_cfrna.model_comparison import THRESHOLD_ON, comparison_table, summary_markdown
from pdac_cfrna.runs import RUNS_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", default=str(RUNS_ROOT), help="folder holding the run folders")
    parser.add_argument(
        "--out-dir", default=str(REPO_ROOT / "reports"), help="where to write the md and csv"
    )
    parser.add_argument(
        "--threshold-on",
        choices=THRESHOLD_ON,
        default="cedar",
        help="which threshold runs to read (default cedar)",
    )
    args = parser.parse_args()

    table = comparison_table(args.runs, threshold_on=args.threshold_on)
    text = "## Model comparison on BCC\n\n" + summary_markdown(table)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model_comparison.md").write_text(text, encoding="utf-8")
    table.to_csv(out_dir / "model_comparison.csv", index=False)
    figures = out_dir / "confusion_matrices"
    figures.mkdir(exist_ok=True)
    for _, row in table.dropna(subset=["threshold_folder"]).iterrows():
        source = Path(args.runs) / row["threshold_folder"] / "confusion_matrices.png"
        if source.is_file():
            target = f"{row['task']}-{row['model']}-{row['version']}.png"
            shutil.copyfile(source, figures / target)
    print(text)
    missing = int(table[["run_folder", "threshold_folder"]].isna().any(axis=1).sum())
    if missing:
        print(f"{missing} of {len(table)} rows are not run yet: scripts/run_model_comparison.py")
    print(f"Written: {out_dir / 'model_comparison.md'}, model_comparison.csv, {figures}")


if __name__ == "__main__":
    main()
