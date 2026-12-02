import json

import numpy as np
import pandas as pd
import pytest
import yaml

from pdac_cfrna.model_config import ModelConfig
from pdac_cfrna.run_config import CONFIG_DIR, load_run_config
from pdac_cfrna.tuning import (
    SearchSpace,
    cv_aucs,
    load_search_space,
    search_space_path,
    suggest,
    tune,
    tuned_patch,
)

optuna = pytest.importorskip("optuna")


def _data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    index = [f"s{i}" for i in range(40)]
    X = pd.DataFrame(rng.poisson(20, size=(40, 4)).astype(float), index=index, columns=list("abcd"))
    y = pd.Series([1] * 12 + [0] * 28, index=index)
    X.loc[y == 1, "a"] += 15
    return X, y


def _rf() -> ModelConfig:
    return ModelConfig(name="rf", type="random_forest", params={"n_estimators": 10})


def _space(**params) -> SearchSpace:
    return SearchSpace.model_validate({"model": "random_forest", "params": params})


# ---------- search space files ----------


@pytest.mark.parametrize(
    "path", sorted((CONFIG_DIR / "search").glob("*.yaml")), ids=lambda p: p.stem
)
def test_every_shipped_search_space_is_valid(path):
    space = load_search_space(path, path.stem)
    assert space.model == path.stem


def test_every_model_type_has_a_search_space():
    from pdac_cfrna.classifiers import CLASSIFIERS

    for kind in CLASSIFIERS:
        assert search_space_path(kind).is_file()


def test_a_setting_the_model_does_not_have_is_rejected():
    with pytest.raises(ValueError, match="num_leaves"):
        _space(num_leaves={"type": "int", "low": 2, "high": 5})


def test_a_range_the_model_would_reject_is_rejected():
    with pytest.raises(ValueError, match="min_samples_leaf"):
        _space(min_samples_leaf={"type": "int", "low": 0, "high": 5})


@pytest.mark.parametrize(
    "bad",
    [
        {"type": "int", "low": 5, "high": 2},
        {"type": "int", "low": 1},
        {"type": "int", "low": 1.5, "high": 4},
        {"type": "float", "low": 0, "high": 1, "log": True},
        {"type": "categorical"},
        {"type": "categorical", "choices": [1], "low": 1},
        {"type": "int", "low": 1, "high": 5, "spread": 2},
    ],
)
def test_badly_written_ranges_are_rejected(bad):
    with pytest.raises(ValueError):
        _space(max_features=bad)


def test_a_search_space_for_another_model_is_refused(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "model": "random_forest",
                "params": {"max_features": {"type": "int", "low": 1, "high": 3}},
            }
        )
    )
    with pytest.raises(ValueError, match="lightgbm"):
        load_search_space(path, "lightgbm")


def test_a_missing_search_space_lists_the_available_ones(tmp_path):
    with pytest.raises(FileNotFoundError, match="available"):
        search_space_path("nope", tmp_path)


# ---------- suggest and cross-validation ----------


def test_suggested_values_stay_inside_their_ranges():
    space = _space(
        max_features={"type": "int", "low": 1, "high": 3},
        n_estimators={"type": "int", "low": 10, "high": 50, "step": 10},
        bootstrap={"type": "categorical", "choices": [True, False]},
    )
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(20):
        values = suggest(study.ask(), space)
        assert 1 <= values["max_features"] <= 3
        assert values["n_estimators"] in {10, 20, 30, 40, 50}
        assert values["bootstrap"] in {True, False}


def test_cv_gives_one_auc_per_fold_and_is_repeatable():
    X, y = _data()
    a = cv_aucs(X, y, _rf(), n_synthetic=None, folds=3, repeats=2, seed=1)
    b = cv_aucs(X, y, _rf(), n_synthetic=None, folds=3, repeats=2, seed=1)
    assert len(a) == 6
    assert a == b
    assert all(0 <= v <= 1 for v in a)


# ---------- the study and its output ----------


def test_tuning_finds_values_in_the_space_and_reports_the_default():
    X, y = _data()
    space = _space(max_features={"type": "int", "low": 1, "high": 4})
    result = tune(X, y, _rf(), space, None, n_trials=4, folds=3, repeats=1, seed=0)
    assert 1 <= result.best_values["max_features"] <= 4
    assert result.model.params["max_features"] == result.best_values["max_features"]
    assert result.model.params["n_estimators"] == 10  # untuned settings are kept
    assert result.model.name == "rf_tuned"
    assert len(result.trials) == 4
    assert result.trials["mean_auc"].iloc[0] == pytest.approx(result.best_auc)
    assert 0 <= result.default_auc <= 1


def test_tuning_is_repeatable_with_the_same_seed():
    X, y = _data()
    space = _space(max_features={"type": "int", "low": 1, "high": 4})
    a = tune(X, y, _rf(), space, None, n_trials=3, folds=3, repeats=1, seed=2)
    b = tune(X, y, _rf(), space, None, n_trials=3, folds=3, repeats=1, seed=2)
    assert a.best_values == b.best_values
    assert a.best_auc == b.best_auc


def test_a_space_for_another_model_is_refused_by_tune():
    X, y = _data()
    space = SearchSpace.model_validate(
        {"model": "lightgbm", "params": {"num_leaves": {"type": "int", "low": 2, "high": 5}}}
    )
    with pytest.raises(ValueError, match="random_forest"):
        tune(X, y, _rf(), space, None, n_trials=1, folds=3, repeats=1)


def test_the_saved_tuned_model_works_as_a_patch(tmp_path):
    tuned = ModelConfig(
        name="lightgbm_tuned", type="lightgbm", params={"num_leaves": 4, "learning_rate": 0.1}
    )
    path = tmp_path / "tuned_model.json"
    path.write_text(json.dumps(tuned_patch(tuned)), encoding="utf-8")
    cfg = load_run_config(patch_files=[path])  # default model is the random forest
    assert cfg.model == tuned
    again = load_run_config(patch_files=[path], model_config="lightgbm")
    assert again.model == tuned


def test_the_default_is_kept_when_no_trial_beats_it(monkeypatch):
    import pdac_cfrna.tuning as tuning

    X, y = _data()
    model = _rf()

    def fake_cv(X, y, cfg, *args):
        return [0.99, 0.98] if cfg.params == model.params else [0.6, 0.5]

    monkeypatch.setattr(tuning, "cv_aucs", fake_cv)
    space = _space(max_features={"type": "int", "low": 2, "high": 4})
    result = tune(X, y, model, space, None, n_trials=3, folds=3, repeats=1)
    assert result.kept_default
    assert result.model == model
    assert result.best_values == {}
    assert result.best_auc == pytest.approx(result.default_auc)
    assert len(result.trials) == 3
