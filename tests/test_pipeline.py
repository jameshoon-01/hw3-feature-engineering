"""pipeline, 실험 구성 테스트"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from fake_data import make_fake_titanic

from fe.data import TARGET, split, validate
from fe.experiments import BASE, REF, evaluate, experiment_plan, make_cv, multicollinearity_table
from fe.pipeline import (
    MODEL_NAMES,
    Config,
    CorrelationFilter,
    build_pipeline,
    feature_names,
    make_model,
    select_columns,
)

DF = make_fake_titanic(300, seed=1)
X, y = DF.drop(columns=[TARGET]), DF[TARGET]


def test_fake_data_matches_expected_schema():
    validate(DF)


def test_validate_rejects_unexpected_missing_pattern():
    broken = DF.copy()
    broken.loc[0, "Fare"] = np.nan  # 예상 밖 결측
    try:
        validate(broken)
    except ValueError:
        return
    raise AssertionError("결측 위치가 전제와 다르면 ValueError가 나야 한다")


def test_base_uses_only_complete_numeric_columns():
    assert select_columns(BASE) == (["Pclass", "SibSp", "Parch", "Fare"], [])


def test_every_experiment_fits_and_predicts():
    for _, name, cfg in experiment_plan():
        for model_name in MODEL_NAMES:
            pipe = build_pipeline(cfg, make_model(model_name)).fit(X, y)
            proba = pipe.predict_proba(X)
            assert proba.shape == (len(X), 2), (name, model_name)
            assert not np.isnan(proba).any(), (name, model_name)


def test_required_table_matches_assignment():
    """과제 필수 표 구성 확인 (Base, Exp-1~3)"""
    f = {name: cfg for group, name, cfg in experiment_plan() if group == "F"}
    spec = {"Base": (None, None, None, False), "Exp-1": ("mean", "onehot", "standard", False),
            "Exp-2": ("median", "ordinal", "minmax", True), "Exp-3": ("most_frequent", "onehot", "robust", True)}
    for name, (imputer, encoder, scaler, selection) in spec.items():
        cfg = f[name]
        assert (cfg.imputer, cfg.encoder, cfg.scaler) == (imputer, encoder, scaler), name
        assert (cfg.top_n is not None) == selection and (cfg.corr_threshold is not None) == selection, name


def test_factor_groups_change_one_factor_from_reference():
    ref = REF.as_row()
    for group, name, cfg in experiment_plan():
        if group in "ABCD":
            changed = [k for k, v in cfg.as_row().items() if v != ref[k]]
            assert len(changed) <= 1, (name, changed)


def test_correlation_filter_keeps_the_feature_closer_to_target():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    noisy_copy = a + rng.normal(scale=0.3, size=500)  # a와 상관 높음, 타깃과는 a보다 약함
    other = rng.normal(size=500)
    target = (a + 0.3 * other > 0).astype(int)
    flt = CorrelationFilter(0.8).fit(np.column_stack([noisy_copy, a, other]), target)
    assert flt.get_support().tolist() == [False, True, True]
    assert flt.dropped_[0][:2] == (0, 1)


def test_correlation_filter_handles_constant_column():
    rng = np.random.default_rng(1)
    data = np.column_stack([rng.normal(size=100), np.ones(100)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # 0으로 나누기 경고가 나면 실패
        flt = CorrelationFilter(0.8).fit(data, (data[:, 0] > 0).astype(int))
    assert flt.get_support().tolist() == [True, True]


def test_selection_steps_and_feature_names():
    pipe = build_pipeline(Config(corr_threshold=0.8, top_n=5), make_model("LR")).fit(X, y)
    n_all = len(feature_names(pipe, "preprocess"))
    n_decorrelated = len(feature_names(pipe, "decorrelate"))
    assert n_all >= n_decorrelated >= 5
    assert len(feature_names(pipe)) == pipe.named_steps["model"].n_features_in_ == 5


def test_top_n_larger_than_remaining_features_keeps_all():
    pipe = build_pipeline(Config(encoder="ordinal", corr_threshold=0.5, top_n=50), make_model("LR")).fit(X, y)
    assert len(feature_names(pipe)) == len(feature_names(pipe, "decorrelate"))


def test_flag_imputer_adds_missing_indicator():
    pipe = build_pipeline(Config(imputer="median+flag"), make_model("LR")).fit(X, y)
    assert "missingindicator_Age" in feature_names(pipe)


def test_multicollinearity_table_lists_dropped_features():
    table = multicollinearity_table(X, y)
    assert set(table.columns) >= {"experiments", "dropped", "kept_with", "r"}
    assert (table["r"].abs() >= 0.8).all()


def test_preprocessing_is_fit_on_training_rows_only():
    """대치값이 학습 데이터로만 계산되는지"""
    train, valid = X.iloc[:200], X.iloc[200:].copy()
    valid["Age"] = valid["Age"] + 100  # 검증 쪽 분포를 일부러 크게 바꾼다
    cfg = Config(imputer="median", scaler=None)
    pipe = build_pipeline(cfg, make_model("LR")).fit(train, y.iloc[:200])
    imputer = pipe.named_steps["preprocess"].named_transformers_["num"]
    age_position = select_columns(cfg)[0].index("Age")
    assert imputer.statistics_[age_position] == train["Age"].median()
    pipe.predict(valid)  # transform만 적용


def test_unseen_category_does_not_break_prediction():
    seen = X["Embarked"] != "Q"
    for encoder in ("onehot", "ordinal"):
        pipe = build_pipeline(Config(encoder=encoder), make_model("LR")).fit(X[seen], y[seen])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # 처음 보는 범주 경고 무시
            assert len(pipe.predict(X[~seen])) == (~seen).sum()


def test_same_seed_gives_same_scores():
    cv = make_cv(n_repeats=1)
    cfg = Config(corr_threshold=0.8, top_n=8)
    first = evaluate(cfg, "RF", X, y, cv, n_jobs=1)
    second = evaluate(cfg, "RF", X, y, cv, n_jobs=1)
    assert first["roc_auc"].tolist() == second["roc_auc"].tolist()


def test_split_is_stratified_and_reproducible():
    a = split(DF)
    b = split(DF)
    assert a[0].index.tolist() == b[0].index.tolist()
    assert abs(a[2].mean() - a[3].mean()) < 0.02  # train/test의 타깃 비율이 거의 같다


if __name__ == "__main__":
    for name, func in list(globals().items()):
        if name.startswith("test_"):
            func()
            print("통과:", name)
