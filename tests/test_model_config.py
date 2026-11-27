import pytest

from pdac_cfrna.model_config import ModelConfig
from pdac_cfrna.run_config import load_run_config


def _load(content: dict) -> ModelConfig:
    return ModelConfig.model_validate(content)


def _valid() -> dict:
    return {
        "name": "m",
        "type": "random_forest",
        "params": {
            "n_estimators": 10,
            "max_features": 1,
            "min_samples_leaf": 1,
            "bootstrap": True,
        },
    }


def test_shipped_paper_config_has_the_papers_settings():
    cfg = load_run_config().model
    assert cfg.type == "random_forest"
    assert cfg.params == {
        "n_estimators": 250,
        "max_features": 1,
        "min_samples_leaf": 1,
        "bootstrap": True,
    }


def test_valid_settings_load():
    assert _load(_valid()).params["n_estimators"] == 10


def test_settings_left_out_are_filled_with_the_defaults_of_the_model():
    cfg = _load({"name": "m", "type": "random_forest", "params": {"n_estimators": 10}})
    assert cfg.params["n_estimators"] == 10
    assert cfg.params["max_features"] == 1


def test_seed_is_rejected_because_it_belongs_to_the_experiment():
    with pytest.raises(ValueError, match="seed"):
        _load({**_valid(), "params": {**_valid()["params"], "seed": 42}})
    with pytest.raises(ValueError, match="seed"):
        _load({**_valid(), "seed": 42})


@pytest.mark.parametrize(
    "bad",
    [{"n_estimators": 0}, {"max_features": 0}, {"min_samples_leaf": 0}],
)
def test_out_of_range_values_are_rejected(bad):
    with pytest.raises(ValueError):
        _load({**_valid(), "params": {**_valid()["params"], **bad}})


def test_a_bad_name_is_rejected():
    with pytest.raises(ValueError):
        _load({**_valid(), "name": "has space"})


def test_a_setting_of_another_model_is_rejected():
    with pytest.raises(ValueError, match="max_features"):
        _load({"name": "m", "type": "lightgbm", "params": {"max_features": 1}})


def test_unknown_type_lists_the_choices():
    with pytest.raises(ValueError, match="random_forest"):
        _load({"name": "m", "type": "svm"})


def test_missing_type_is_rejected():
    with pytest.raises(ValueError, match="type"):
        _load({"name": "m", "params": {}})
