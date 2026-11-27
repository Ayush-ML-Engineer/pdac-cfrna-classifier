import numpy as np
import pandas as pd
import pytest

from pdac_cfrna.classifiers import CLASSIFIERS, check_params, classifier_steps
from pdac_cfrna.model_config import ModelConfig
from pdac_cfrna.models import build_paper_pipeline, score_task


def _installed(kind: str) -> bool:
    try:
        classifier_steps(kind, {}, 0)
    except ImportError:
        return False
    return True


KINDS = [pytest.param(k, id=k) for k in CLASSIFIERS]


def _data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    index = [f"s{i}" for i in range(40)]
    X = pd.DataFrame(rng.poisson(20, size=(40, 4)).astype(float), index=index, columns=list("abcd"))
    y = pd.Series([1] * 12 + [0] * 28, index=index)
    X.loc[y == 1, "a"] += 25
    return X, y


@pytest.mark.parametrize("kind", KINDS)
def test_every_model_has_defaults_that_validate(kind):
    assert isinstance(check_params(kind, {}), dict)


@pytest.mark.parametrize("kind", KINDS)
def test_every_model_ends_its_steps_with_clf(kind):
    if not _installed(kind):
        pytest.skip(f"{kind} is not installed")
    steps = classifier_steps(kind, {}, 0)
    assert steps[-1][0] == "clf"


@pytest.mark.parametrize("kind", KINDS)
def test_every_model_scores_in_the_pipeline_and_is_repeatable(kind):
    if not _installed(kind):
        pytest.skip(f"{kind} is not installed")
    X, y = _data()
    model = ModelConfig(name="t", type=kind, params={"n_estimators": 20})
    train, test = X.iloc[:30], X.iloc[30:]
    a = score_task(train, y.iloc[:30], test, 1, model, 5)
    b = score_task(train, y.iloc[:30], test, 1, model, 5)
    assert a.name == "pdac_score"
    assert list(a.index) == list(test.index)
    assert ((a >= 0) & (a <= 1)).all()
    pd.testing.assert_series_equal(a, b)
    pipe = build_paper_pipeline(12, 1, model, 5)
    names = list(pipe.named_steps)
    assert names[:2] == ["log", "smote"]
    assert names[-1] == "clf"


@pytest.mark.parametrize("kind", ["lightgbm", "xgboost"])
def test_boosted_models_rank_a_clear_signal_correctly(kind):
    if not _installed(kind):
        pytest.skip(f"{kind} is not installed")
    from sklearn.metrics import roc_auc_score

    X, y = _data()
    model = ModelConfig(name="t", type=kind)
    train_idx = list(range(0, 8)) + list(range(12, 32))
    test_idx = [i for i in range(40) if i not in train_idx]
    scores = score_task(X.iloc[train_idx], y.iloc[train_idx], X.iloc[test_idx], 0, model, 5)
    assert roc_auc_score(y.iloc[test_idx], scores) > 0.9


def test_gene_names_with_special_characters_do_not_break_lightgbm():
    if not _installed("lightgbm"):
        pytest.skip("lightgbm is not installed")
    X, y = _data()
    X.columns = ["a[1]", "b:2", "c,3", 'd"4']
    model = ModelConfig(name="t", type="lightgbm", params={"n_estimators": 10})
    scores = score_task(X.iloc[:30], y.iloc[:30], X.iloc[30:], 0, model, 5)
    assert len(scores) == 10
