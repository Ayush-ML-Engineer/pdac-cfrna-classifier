"""The classifiers the pipeline can use, one entry per model family.

Every model has two parts: a parameter class (its settings, checked when the config is loaded)
and a function that builds the pipeline steps that come after SMOTE. The pipeline itself
(`models.build_paper_pipeline`) knows nothing about any particular model; it asks this registry.

To add a model:
1. write its parameter class (extra keys are errors, defaults are the starting values),
2. write a `_<name>_steps(params, seed)` function; if the model needs something special
   (scaling, an extra step, a special argument) it is done there and nowhere else,
3. add one line to `CLASSIFIERS`,
4. add `configs/models/<name>.yaml` so `--model-config <name>` works.
The last step must be named "clf": the rest of the code looks the classifier up by that name.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import FunctionTransformer

Step = tuple[str, Any]


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RandomForestParams(_Params):
    """The random forest of Moore et al. 2025."""

    n_estimators: int = Field(250, ge=1)
    max_features: int = Field(1, ge=1)
    min_samples_leaf: int = Field(1, ge=1)
    bootstrap: bool = True


class LightGBMParams(_Params):
    """Starting values for about 150 samples, not tuned. Small trees, small leaves."""

    n_estimators: int = Field(200, ge=1)
    learning_rate: float = Field(0.05, gt=0)
    num_leaves: int = Field(7, ge=2)
    max_depth: int = Field(-1, ge=-1)  # -1 = no limit (num_leaves limits the tree)
    min_child_samples: int = Field(5, ge=1)  # LightGBM's default of 20 is too big for this data
    subsample: float = Field(0.8, gt=0, le=1)
    subsample_freq: int = Field(1, ge=0)  # subsample is ignored unless this is at least 1
    colsample_bytree: float = Field(0.8, gt=0, le=1)
    reg_lambda: float = Field(1.0, ge=0)


class XGBoostParams(_Params):
    """Starting values for about 150 samples, not tuned. Shallow trees."""

    n_estimators: int = Field(200, ge=1)
    learning_rate: float = Field(0.05, gt=0)
    max_depth: int = Field(3, ge=1)
    min_child_weight: float = Field(1.0, ge=0)
    subsample: float = Field(0.8, gt=0, le=1)
    colsample_bytree: float = Field(0.8, gt=0, le=1)
    reg_lambda: float = Field(1.0, ge=0)


def _drop_gene_names() -> Step:
    """A step that turns the table into a plain array.

    LightGBM and XGBoost reject feature names with characters such as [ ] < : , or a quote, and
    the pipeline hands them a table with the gene names. The genes stay in the same order, so
    nothing is lost; the bundle keeps the gene list.
    """
    return ("to_array", FunctionTransformer(np.asarray))


def _random_forest_steps(params: RandomForestParams, seed: int) -> list[Step]:
    return [("clf", RandomForestClassifier(**params.model_dump(), random_state=seed))]


def _lightgbm_steps(params: LightGBMParams, seed: int) -> list[Step]:
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("lightgbm is not installed; run: uv add lightgbm") from exc
    # n_jobs=1 and force_row_wise keep runs repeatable and quiet on small data.
    clf = LGBMClassifier(
        **params.model_dump(), random_state=seed, n_jobs=1, force_row_wise=True, verbose=-1
    )
    return [_drop_gene_names(), ("clf", clf)]


def _xgboost_steps(params: XGBoostParams, seed: int) -> list[Step]:
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("xgboost is not installed; run: uv add xgboost") from exc
    clf = XGBClassifier(
        **params.model_dump(),
        random_state=seed,
        n_jobs=1,
        tree_method="hist",
        eval_metric="logloss",
        verbosity=0,
    )
    return [_drop_gene_names(), ("clf", clf)]


@dataclass(frozen=True)
class ClassifierSpec:
    """One model family: its checked settings and the pipeline steps built from them."""

    params: type[_Params]
    steps: Callable[[Any, int], list[Step]]


CLASSIFIERS: dict[str, ClassifierSpec] = {
    "random_forest": ClassifierSpec(RandomForestParams, _random_forest_steps),
    "lightgbm": ClassifierSpec(LightGBMParams, _lightgbm_steps),
    "xgboost": ClassifierSpec(XGBoostParams, _xgboost_steps),
}


def check_params(kind: str, params: dict[str, Any]) -> dict[str, Any]:
    """The full settings of a model family: the given values plus the defaults of the rest.

    Raises:
        ValueError: unknown model type, or a setting the model does not have or cannot accept.
    """
    if kind not in CLASSIFIERS:
        raise ValueError(f"unknown model type {kind!r}; choose one of {sorted(CLASSIFIERS)}")
    checked: dict[str, Any] = CLASSIFIERS[kind].params.model_validate(params).model_dump()
    return checked


def classifier_steps(kind: str, params: dict[str, Any], seed: int) -> list[Step]:
    """The pipeline steps that follow SMOTE for this model; the last one is named "clf"."""
    spec = CLASSIFIERS[kind]
    return spec.steps(spec.params.model_validate(params), seed)
