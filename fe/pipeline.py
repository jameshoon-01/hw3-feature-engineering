"""실험 설정(Config)으로 sklearn Pipeline 만들기

순서: 파생변수 -> [수치형 대치 | 범주형 대치 -> 인코딩] -> 스케일링 -> 상관 필터 -> 상위 N개 -> 모델
전처리가 모두 Pipeline 안에 있어서 교차검증 때 각 fold의 학습 데이터로만 fit됨
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectorMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)
from sklearn.utils.validation import check_is_fitted, validate_data

from fe.data import CAT_RAW, COLS_WITH_NA, NUM_RAW, SEED
from fe.features import CAT_DERIVED, NUM_DERIVED, add_features

# 수치형 결측 대치 (median+flag: 중앙값 + 결측 여부 컬럼)
IMPUTERS = ("mean", "median", "most_frequent", "median+flag")
ENCODERS = ("onehot", "ordinal")
SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
MODEL_NAMES = ("LR", "RF")


@dataclass(frozen=True)
class Config:
    """실험 하나의 전처리 설정 (None이면 그 처리 안 함)"""

    imputer: str | None = "median"        # mean, median, most_frequent, median+flag
    encoder: str | None = "onehot"        # onehot, ordinal(Label Encoding)
    scaler: str | None = "standard"       # standard, minmax, robust
    corr_threshold: float | None = None   # 상관계수 절댓값이 이 값 이상인 쌍은 하나만 남김
    top_n: int | None = None              # RF 중요도 상위 N개만 사용
    derived: bool = True                  # 파생변수 사용 여부

    def __post_init__(self):
        if self.imputer not in (None, *IMPUTERS):
            raise ValueError(f"imputer: {self.imputer!r}")
        if self.encoder not in (None, *ENCODERS):
            raise ValueError(f"encoder: {self.encoder!r}")
        if self.scaler not in (None, *SCALERS):
            raise ValueError(f"scaler: {self.scaler!r}")
        if self.corr_threshold is not None and not 0 < self.corr_threshold <= 1:
            raise ValueError(f"corr_threshold: {self.corr_threshold!r}")
        if self.top_n is not None and self.top_n < 1:
            raise ValueError(f"top_n: {self.top_n!r}")

    def as_row(self) -> dict:
        """결과 표에 넣을 값"""
        return {
            "imputer": self.imputer or "none",
            "encoder": self.encoder or "none",
            "scaler": self.scaler or "none",
            "corr": "none" if self.corr_threshold is None else f"{self.corr_threshold:g}",
            "top_n": self.top_n or "all",
            "derived": "O" if self.derived else "X",
        }

    @property
    def config_id(self) -> str:
        """구성 구분용 문자열 (예: 'median|onehot|standard|none|all|O')"""
        return "|".join(str(v) for v in self.as_row().values())


def select_columns(cfg: Config) -> tuple[list[str], list[str]]:
    """사용할 (수치형, 범주형) 컬럼

    인코딩을 안 하면 범주형 컬럼을, 결측 처리를 안 하면 결측 있는 컬럼을 뺀다.
    그래서 Base는 Pclass, SibSp, Parch, Fare만 사용
    """
    num = NUM_RAW + (NUM_DERIVED if cfg.derived else [])
    cat = CAT_RAW + (CAT_DERIVED if cfg.derived else [])
    if cfg.encoder is None:
        cat = []
    if cfg.imputer is None:
        num = [c for c in num if c not in COLS_WITH_NA]
        cat = [c for c in cat if c not in COLS_WITH_NA]
    return num, cat


def make_imputer(spec: str) -> SimpleImputer:
    strategy, _, flag = spec.partition("+")
    return SimpleImputer(strategy=strategy, add_indicator=(flag == "flag"))


def make_encoder(kind: str):
    if kind == "onehot":
        # Sex처럼 값이 2개인 변수는 컬럼 하나만
        return OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)
    # Label Encoding (LabelEncoder는 y용이라 X에는 OrdinalEncoder 사용)
    return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)


def make_preprocessor(cfg: Config) -> ColumnTransformer:
    """수치형/범주형 전처리 후 결합 (ColumnTransformer)"""
    num_cols, cat_cols = select_columns(cfg)

    num_step = make_imputer(cfg.imputer) if cfg.imputer else "passthrough"
    transformers = [("num", num_step, num_cols)]

    if cat_cols:
        cat_steps = [("encode", make_encoder(cfg.encoder))]
        if cfg.imputer:
            # 범주형 결측(Embarked)은 항상 최빈값
            cat_steps.insert(0, ("impute", SimpleImputer(strategy="most_frequent")))
        transformers.append(("cat", Pipeline(cat_steps), cat_cols))

    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


class CorrelationFilter(SelectorMixin, BaseEstimator):
    """다중공선성 제거: 상관계수 절댓값이 threshold 이상인 쌍에서 하나를 뺀다

    타깃과 상관이 큰 특성부터 남기기 때문에 겹치는 두 특성 중 타깃과 더 관련 있는 쪽이 남는다.
    fit 후 속성: support_(남긴 특성), dropped_((뺀 특성, 겹친 특성, r) 목록), target_corr_
    """

    def __init__(self, threshold: float = 0.8):
        self.threshold = threshold

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        Z = X - X.mean(axis=0)
        norms = np.sqrt((Z ** 2).sum(axis=0))
        Z = Z / np.where(norms > 0, norms, 1.0)  # 상수 열 처리
        corr = Z.T @ Z
        yz = (y - y.mean()) / max(np.sqrt(((y - y.mean()) ** 2).sum()), 1e-12)
        target = np.abs(Z.T @ yz)

        kept, dropped = [], []
        for j in np.argsort(-target, kind="stable"):
            partner = max(kept, key=lambda k: abs(corr[j, k]), default=None)
            if partner is not None and abs(corr[j, partner]) >= self.threshold:
                dropped.append((int(j), int(partner), float(corr[j, partner])))
            else:
                kept.append(int(j))
        self.support_ = np.isin(np.arange(X.shape[1]), kept)
        self.dropped_ = dropped
        self.target_corr_ = target
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_


class AtMost:
    """max_features 값 (남은 특성이 N개보다 적으면 전부)"""

    def __init__(self, n: int):
        self.n = n

    def __call__(self, X) -> int:
        return min(self.n, X.shape[1])

    def __repr__(self) -> str:
        return f"AtMost({self.n})"


def make_model(name: str):
    if name == "LR":
        # 스케일링 안 한 경우에도 수렴하도록 max_iter를 크게
        return LogisticRegression(max_iter=5000)
    if name == "RF":
        return RandomForestClassifier(n_estimators=300, random_state=SEED)
    raise ValueError(f"모델 이름은 {MODEL_NAMES} 중 하나여야 합니다: {name!r}")


def build_pipeline(cfg: Config, model) -> Pipeline:
    """원본 DataFrame을 받아 예측까지 하는 Pipeline"""
    steps = []
    if cfg.derived:
        steps.append(("features", FunctionTransformer(add_features)))
    steps.append(("preprocess", make_preprocessor(cfg)))
    if cfg.scaler:
        # 결합 후 스케일링 (인코딩된 컬럼 포함)
        steps.append(("scale", SCALERS[cfg.scaler]()))
    if cfg.corr_threshold:
        steps.append(("decorrelate", CorrelationFilter(cfg.corr_threshold)))
    if cfg.top_n:
        # RF 중요도 상위 N개 (threshold=-inf라서 max_features로만 개수 결정)
        ranker = RandomForestClassifier(n_estimators=300, random_state=SEED)
        steps.append(("select", SelectFromModel(ranker, max_features=AtMost(cfg.top_n), threshold=-np.inf)))
    steps.append(("model", model))
    return Pipeline(steps)


def describe_pipeline(pipe: Pipeline) -> str:
    """Pipeline 단계 요약 문자열"""
    lines = []
    for name, step in pipe.steps:
        if name == "features":
            lines.append(f"{name:<12} add_features (파생변수 6개 추가)")
        elif name == "preprocess":
            for i, (kind, transformer, cols) in enumerate(step.transformers):
                label = "수치형" if kind == "num" else "범주형"
                steps = transformer.steps if isinstance(transformer, Pipeline) else [(kind, transformer)]
                chain = " -> ".join("변환 없음" if s == "passthrough" else repr(s) for _, s in steps)
                lines.append(f"{name if i == 0 else '':<12} {label} {len(cols)}개 {cols}: {chain}")
        elif name == "decorrelate":
            lines.append(f"{name:<12} CorrelationFilter(threshold={step.threshold})")
        else:
            lines.append(f"{name:<12} " + " ".join(repr(step).split()))  # 한 줄로
    return "\n".join(lines)


def feature_names(fitted: Pipeline, stage: str = "model") -> list[str]:
    """fit된 Pipeline에서 stage 단계까지 남은 특성 이름 (preprocess / decorrelate / model)"""
    if stage not in ("preprocess", "decorrelate", "model"):
        raise ValueError(f"stage: {stage!r}")
    names = np.asarray(fitted.named_steps["preprocess"].get_feature_names_out())
    if stage == "preprocess":
        return list(names)
    if "decorrelate" in fitted.named_steps:
        names = names[fitted.named_steps["decorrelate"].get_support()]
    if stage == "decorrelate":
        return list(names)
    if "select" in fitted.named_steps:
        names = names[fitted.named_steps["select"].get_support()]
    return list(names)
