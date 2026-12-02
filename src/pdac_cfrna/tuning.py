"""Hyperparameter tuning for any registered model, on the training cohort only.

What is searched is not code: each model has a search space file, configs/search/<type>.yaml,
listing the settings to tune and their ranges. Settings it does not list keep the values of the
model config. The tuner itself knows nothing about any model; it asks Optuna for values inside the
ranges, builds a `model_config.ModelConfig` from them and scores it with repeated stratified
cross-validation through `models.score_task` (SMOTE inside each fold, as everywhere else).

Every trial is scored on the same folds, and the untuned settings are scored on them too, so
"default" and "tuned" can be compared directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from pdac_cfrna.classifiers import CLASSIFIERS, check_params
from pdac_cfrna.model_config import ModelConfig
from pdac_cfrna.models import score_task
from pdac_cfrna.run_config import CONFIG_DIR, read_yaml_mapping


class ParamRange(BaseModel):
    """The range of one setting: int or float between low and high, or a list of choices."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["int", "float", "categorical"]
    low: float | None = None
    high: float | None = None
    step: float | None = None
    log: bool = False
    choices: list[Any] | None = None

    @model_validator(mode="after")
    def _check(self) -> ParamRange:
        if self.type == "categorical":
            if not self.choices:
                raise ValueError("a categorical setting needs a non-empty 'choices' list")
            if self.low is not None or self.high is not None:
                raise ValueError("a categorical setting takes 'choices', not 'low' and 'high'")
            return self
        if self.low is None or self.high is None:
            raise ValueError(f"an {self.type} setting needs 'low' and 'high'")
        if self.low >= self.high:
            raise ValueError(f"'low' ({self.low}) must be below 'high' ({self.high})")
        if self.log and self.low <= 0:
            raise ValueError("a log range needs 'low' above 0")
        if self.log and self.step is not None:
            raise ValueError("'step' cannot be combined with 'log'")
        if self.type == "int" and not (
            float(self.low).is_integer() and float(self.high).is_integer()
        ):
            raise ValueError("an int setting needs whole numbers for 'low' and 'high'")
        return self

    def edges(self) -> list[Any]:
        """The extreme values this range can produce (to check them against the model)."""
        if self.type == "categorical":
            return list(self.choices or [])
        low, high = float(self.low or 0.0), float(self.high or 0.0)
        if self.type == "int":
            return [int(low), int(high)]
        return [low, high]


class SearchSpace(BaseModel):
    """configs/search/<type>.yaml: the model type and the ranges of the settings to tune."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    params: dict[str, ParamRange]

    @model_validator(mode="after")
    def _check(self) -> SearchSpace:
        if self.model not in CLASSIFIERS:
            raise ValueError(
                f"unknown model type {self.model!r}; choose one of {sorted(CLASSIFIERS)}"
            )
        if not self.params:
            raise ValueError("a search space needs at least one setting under 'params'")
        allowed = set(CLASSIFIERS[self.model].params.model_fields)
        unknown = sorted(set(self.params) - allowed)
        if unknown:
            raise ValueError(
                f"{self.model} has no setting(s) {unknown}; its settings are {sorted(allowed)}"
            )
        for name, rng in self.params.items():
            for value in rng.edges():
                try:
                    check_params(self.model, {name: value})
                except ValueError as exc:
                    raise ValueError(
                        f"range of {name!r} allows {value!r}, which {self.model} rejects"
                    ) from exc
        return self


def search_space_path(model_type: str, config_dir: Path = CONFIG_DIR) -> Path:
    """configs/search/<model_type>.yaml, with the available names listed if it is missing."""
    folder = config_dir / "search"
    path = folder / f"{model_type}.yaml"
    if not path.is_file():
        available = sorted(p.stem for p in folder.glob("*.yaml")) if folder.is_dir() else []
        raise FileNotFoundError(
            f"no search space for model type {model_type!r} in {folder}; available: {available}"
        )
    return path


def load_search_space(path: Path, model_type: str) -> SearchSpace:
    """Read and check a search space file; it must be for `model_type`.

    Raises:
        ValueError: the file is for another model type, or a setting or range is invalid.
    """
    space: SearchSpace = SearchSpace.model_validate(read_yaml_mapping(path))
    if space.model != model_type:
        raise ValueError(
            f"{path} is a search space for {space.model!r}, but the model is {model_type!r}"
        )
    return space


def suggest(trial: Any, space: SearchSpace) -> dict[str, Any]:
    """Ask an Optuna trial for one value of every setting in the search space."""
    values: dict[str, Any] = {}
    for name, rng in space.params.items():
        if rng.type == "categorical":
            values[name] = trial.suggest_categorical(name, rng.choices)
        elif rng.type == "int":
            step = int(rng.step) if rng.step else 1
            values[name] = trial.suggest_int(
                name, int(rng.low or 0), int(rng.high or 0), step=step, log=rng.log
            )
        else:
            values[name] = trial.suggest_float(
                name, float(rng.low or 0), float(rng.high or 0), step=rng.step, log=rng.log
            )
    return values


def cv_aucs(
    X: pd.DataFrame,
    y: pd.Series,
    model: ModelConfig,
    n_synthetic: int | None,
    folds: int = 5,
    repeats: int = 3,
    seed: int = 0,
) -> list[float]:
    """AUC of every fold of repeated stratified cross-validation (same folds for the same seed)."""
    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    aucs = []
    for i, (train, test) in enumerate(splitter.split(X, y)):
        scores = score_task(
            X.iloc[train], y.iloc[train], X.iloc[test], seed + i, model, n_synthetic
        )
        aucs.append(float(roc_auc_score(y.iloc[test], scores)))
    return aucs


def with_params(model: ModelConfig, values: dict[str, Any], name: str | None = None) -> ModelConfig:
    """A copy of `model` with some settings changed (checked like any model config)."""
    changed: ModelConfig = ModelConfig.model_validate(
        {
            "name": name or model.name,
            "description": model.description,
            "type": model.type,
            "params": {**model.params, **values},
        }
    )
    return changed


@dataclass
class TuningResult:
    """The outcome of a study: best settings, their CV AUC, the default's CV AUC, every trial."""

    model: ModelConfig  # the tuned model config (every setting, not only the tuned ones)
    best_values: dict[str, Any]
    best_auc: float
    best_auc_sd: float
    default_auc: float
    default_auc_sd: float
    trials: pd.DataFrame
    kept_default: bool = False  # no trial beat the default settings, so they were kept


def tune(
    X: pd.DataFrame,
    y: pd.Series,
    model: ModelConfig,
    space: SearchSpace,
    n_synthetic: int | None,
    n_trials: int = 50,
    folds: int = 5,
    repeats: int = 3,
    seed: int = 0,
) -> TuningResult:
    """Search the space with Optuna (TPE sampler) for the settings with the highest mean CV AUC.

    `X` and `y` must be training rows only. The default settings of `model` are scored on the same
    folds, so the gain from tuning can be read directly. If no trial beats the default settings,
    the default settings are returned (kept_default is True), so tuning never makes a model worse
    on these folds.
    """
    import optuna

    if space.model != model.type:
        raise ValueError(f"search space is for {space.model!r} but the model is {model.type!r}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    default = cv_aucs(X, y, model, n_synthetic, folds, repeats, seed)

    def objective(trial: Any) -> float:
        aucs = cv_aucs(
            X, y, with_params(model, suggest(trial, space)), n_synthetic, folds, repeats, seed
        )
        trial.set_user_attr("auc_sd", float(np.std(aucs, ddof=1)))
        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)

    rows = [
        {"trial": t.number, "mean_auc": t.value, "auc_sd": t.user_attrs.get("auc_sd"), **t.params}
        for t in study.trials
        if t.value is not None
    ]
    trials = pd.DataFrame(rows).sort_values("mean_auc", ascending=False, kind="stable")
    best = study.best_trial
    default_auc, default_sd = float(np.mean(default)), float(np.std(default, ddof=1))
    if float(best.value or 0.0) <= default_auc:
        return TuningResult(
            model=model,
            best_values={},
            best_auc=default_auc,
            best_auc_sd=default_sd,
            default_auc=default_auc,
            default_auc_sd=default_sd,
            trials=trials.reset_index(drop=True),
            kept_default=True,
        )
    return TuningResult(
        model=with_params(model, best.params, name=f"{model.name}_tuned"),
        best_values=dict(best.params),
        best_auc=float(best.value or 0.0),
        best_auc_sd=float(best.user_attrs["auc_sd"]),
        default_auc=default_auc,
        default_auc_sd=default_sd,
        trials=trials.reset_index(drop=True),
    )


def tuned_patch(model: ModelConfig) -> dict[str, Any]:
    """The tuned model config as a --patch file body: {"model": {...}}."""
    return {"model": model.model_dump(mode="json")}
