"""Tune the settings of a model on the training cohort, and save them for later runs.

Run from the repo root (cmd.exe, one line):
    uv run python scripts/tune_model.py --name tune_lightgbm --model-config lightgbm
        --set dataset.normalization.mode=frozen
        --set dataset.normalization.reference_cohorts=[CEDAR]

What is searched comes from configs/search/<model type>.yaml (or --search-space FILE). Only the
training cohort (CEDAR) is used: the genes are selected on it, and every trial is scored with
repeated stratified cross-validation on it. The validation cohort (BCC) is never touched, so it
stays a fair test for the tuned model.

Written to the run folder:
    tuned_model.json   the tuned model config, usable directly as a patch:
                       ... --patch runs/<this run>/tuned_model.json
    trials.csv         every trial: its settings, mean and spread of the CV AUC
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pdac_cfrna.run_config import add_config_arguments, config_from_args
from pdac_cfrna.runs import tracked_run
from pdac_cfrna.training import load_for_task, select_experiment_genes
from pdac_cfrna.tuning import load_search_space, search_space_path, tune, tuned_patch


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.add_argument("--trials", type=int, default=50, help="settings tried (default 50)")
    parser.add_argument("--folds", type=int, default=5, help="CV folds (default 5)")
    parser.add_argument("--repeats", type=int, default=3, help="CV repeats (default 3)")
    parser.add_argument(
        "--search-space",
        metavar="FILE",
        help="search space YAML (default: configs/search/<model type>.yaml)",
    )
    args = parser.parse_args()
    if args.trials < 1 or args.folds < 2 or args.repeats < 1:
        parser.error("--trials must be at least 1, --folds at least 2, --repeats at least 1")

    cfg = config_from_args(args)  # validated BEFORE the lock and the run folder
    space_path = Path(args.search_space) if args.search_space else search_space_path(cfg.model.type)
    space = load_search_space(space_path, cfg.model.type)

    with tracked_run(cfg) as run:
        exp = cfg.experiment
        genes = select_experiment_genes(cfg)
        ds = load_for_task(cfg.dataset, exp.task)
        train = ds.train_mask.to_numpy()
        X, y = ds.X.loc[train, genes], ds.y[ds.train_mask]
        n_pos = int(y.sum())
        if n_pos < args.folds or len(y) - n_pos < args.folds:
            raise ValueError(f"too few samples per class ({n_pos} PDAC) for {args.folds} folds")

        print(
            f"Tuning {cfg.model.type}: {len(genes)} genes, {len(y)} training samples "
            f"({n_pos} PDAC), {args.trials} trials x {args.folds} folds x {args.repeats} repeats"
        )
        result = tune(
            X,
            y,
            cfg.model,
            space,
            exp.n_synthetic_pdac,
            args.trials,
            args.folds,
            args.repeats,
            exp.seed,
        )

        patch_path = run.dir / "tuned_model.json"
        patch_path.write_text(json.dumps(tuned_patch(result.model), indent=2), encoding="utf-8")
        result.trials.to_csv(run.dir / "trials.csv", index=False)
        run.extra.update(
            model_type=cfg.model.type,
            n_genes=len(genes),
            n_train=len(y),
            n_train_pdac=n_pos,
            n_trials=args.trials,
            folds=args.folds,
            repeats=args.repeats,
            search_space=str(space_path),
            default_cv_auc=result.default_auc,
            default_cv_auc_sd=result.default_auc_sd,
            tuned_cv_auc=result.best_auc,
            tuned_cv_auc_sd=result.best_auc_sd,
            tuned_values=result.best_values,
            kept_default=result.kept_default,
        )

        print(
            f"  default settings: CV AUC {result.default_auc:.3f} (sd {result.default_auc_sd:.3f})"
        )
        print(f"  tuned settings:   CV AUC {result.best_auc:.3f} (sd {result.best_auc_sd:.3f})")
        if result.kept_default:
            print("  No trial beat the default settings, so tuned_model.json has the defaults.")
        for name, value in result.best_values.items():
            print(f"    {name} = {value}")
        print(
            "  The tuned CV AUC is optimistic (the best of many tries on the same folds); "
            "test the tuned model on the validation cohort."
        )
        print(f"  Use it with: --patch {patch_path}")


if __name__ == "__main__":
    main()
