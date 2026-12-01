"""실험 목록과 교차검증

F: 필수 비교표 (Base, Exp-1~3)
A~E: 기준 구성(REF)에서 하나만 바꾼 실험 (A 결측, B 인코딩, C 스케일링, D 파생변수, E 변수 선택)
모든 실험이 같은 fold를 사용 (results/folds.csv)
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, make_scorer, precision_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from fe.data import SEED
from fe.pipeline import MODEL_NAMES, Config, build_pipeline, feature_names, make_model

N_SPLITS = 5
N_REPEATS = 5
CORR = 0.8  # 상관 필터 기준
TOP_N = 8   # Exp-2, Exp-3에서 남길 변수 수

# Base: 전처리 없음 (사용 컬럼은 select_columns 참고)
BASE = Config(imputer=None, encoder=None, scaler=None, derived=False)
# 기준 구성: median + One-Hot + Standard + 파생변수, 변수 선택 없음
REF = Config()

# 한 클래스로만 예측한 fold에서 precision/F1은 0으로
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
}
METRICS = list(SCORING)


def experiment_plan() -> list[tuple[str, str, Config]]:
    """(실험군, 이름, 구성) 목록"""
    # Feature Selection O = 상관 필터 + RF 상위 8개
    plan = [
        ("F", "Base", BASE),
        ("F", "Exp-1", Config(imputer="mean", encoder="onehot", scaler="standard")),
        ("F", "Exp-2", Config(imputer="median", encoder="ordinal", scaler="minmax", corr_threshold=CORR, top_n=TOP_N)),
        ("F", "Exp-3", Config(imputer="most_frequent", encoder="onehot", scaler="robust",
                              corr_threshold=CORR, top_n=TOP_N)),
    ]
    imputers = ("mean", "median", "most_frequent", "median+flag")
    plan += [("A", f"imputer={v}", replace(REF, imputer=v)) for v in imputers]
    plan += [("B", f"encoder={v}", replace(REF, encoder=v)) for v in ("ordinal", "onehot")]
    plan += [("C", f"scaler={v or 'none'}", replace(REF, scaler=v)) for v in (None, "standard", "minmax", "robust")]
    plan += [("D", f"derived={'O' if v else 'X'}", replace(REF, derived=v)) for v in (False, True)]
    # 변수 선택: 없음 -> 상관 필터 -> 상위 12 -> 8 -> 5
    selections = [("none", None, None), ("corr", CORR, None), ("corr+top12", CORR, 12),
                  ("corr+top8", CORR, 8), ("corr+top5", CORR, 5)]
    plan += [("E", f"selection={name}", replace(REF, corr_threshold=c, top_n=n)) for name, c, n in selections]
    return plan


def make_cv(n_repeats: int = N_REPEATS) -> RepeatedStratifiedKFold:
    """층화 5-fold x n_repeats (seed 고정이라 모든 실험이 같은 fold)"""
    return RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=n_repeats, random_state=SEED)


def evaluate(cfg: Config, model_name: str, X, y, cv, n_jobs: int = -1) -> pd.DataFrame:
    """구성 하나 교차검증 (fold별 점수 반환)"""
    pipe = build_pipeline(cfg, make_model(model_name))
    res = cross_validate(
        pipe, X, y, cv=cv, scoring=SCORING,
        return_train_score=True,  # 과적합 확인용
        return_estimator=True,    # 특성 수, LR 반복 횟수 확인용
        n_jobs=n_jobs,
    )
    folds = pd.DataFrame({"fold": range(len(res["fit_time"]))})
    for m in METRICS:
        folds[m] = res[f"test_{m}"]
    for m in METRICS:
        folds[f"train_{m}"] = res[f"train_{m}"]

    models = [est.named_steps["model"] for est in res["estimator"]]
    folds["n_features"] = [m.n_features_in_ for m in models]
    # LR 반복 횟수 (RF는 NaN)
    folds["n_iter"] = [float(np.max(m.n_iter_)) if hasattr(m, "n_iter_") else np.nan for m in models]
    folds["fit_time"] = res["fit_time"]
    return folds


def summarize(folds: pd.DataFrame) -> dict:
    """fold별 점수를 평균/표준편차로 요약"""
    row = {"n_features": int(folds["n_features"].mode().iloc[0])}
    for m in METRICS:
        row[f"{m}_mean"] = folds[m].mean()
        row[f"{m}_std"] = folds[m].std(ddof=1)
    for m in METRICS:
        row[f"{m}_train"] = folds[f"train_{m}"].mean()
    # gap = train - 검증
    row["gap_accuracy"] = row["accuracy_train"] - row["accuracy_mean"]
    row["gap_roc_auc"] = row["roc_auc_train"] - row["roc_auc_mean"]
    row["lr_n_iter"] = folds["n_iter"].mean()
    row["fit_time"] = folds["fit_time"].mean()
    return row


def run_all(X, y, models=MODEL_NAMES, n_repeats: int = N_REPEATS, n_jobs: int = -1, log=print):
    """전체 실험 실행, (summary, folds) 반환"""
    cv = make_cv(n_repeats)
    cache: dict[tuple[Config, str], pd.DataFrame] = {}  # 같은 구성은 한 번만 실행
    summary_rows = []

    for group, name, cfg in experiment_plan():
        for model_name in models:
            key = (cfg, model_name)
            if key not in cache:
                cache[key] = evaluate(cfg, model_name, X, y, cv, n_jobs)
            row = {"group": group, "experiment": name, "model": model_name, **cfg.as_row()}
            row.update(summarize(cache[key]))
            row["config_id"] = cfg.config_id
            summary_rows.append(row)
            log(f"[{group}] {name:<24} {model_name}  "
                f"acc={row['accuracy_mean']:.4f}  f1={row['f1_mean']:.4f}  auc={row['roc_auc_mean']:.4f}")

    fold_frames = []
    for (cfg, model_name), folds in cache.items():
        frame = folds.copy()
        frame.insert(0, "model", model_name)
        frame.insert(0, "config_id", cfg.config_id)
        fold_frames.append(frame)

    return pd.DataFrame(summary_rows), pd.concat(fold_frames, ignore_index=True)


def _fit_until(cfg: Config, step: str, X, y):
    """Pipeline을 step 단계까지만 train 전체로 fit"""
    pipe = build_pipeline(cfg, make_model("RF"))
    names = [name for name, _ in pipe.steps]
    return pipe[: names.index(step) + 1].fit(X, y)


def importance_table(X, y) -> pd.DataFrame:
    """상위 N개 선택 실험의 RF 중요도 순위와 선택 여부 (train 전체 기준, fold마다는 조금 다를 수 있음)"""
    frames = []
    for group, name, cfg in experiment_plan():
        if cfg.top_n is None:
            continue
        fitted = _fit_until(cfg, "select", X, y)
        selector = fitted.named_steps["select"]
        frame = pd.DataFrame({
            "group": group,
            "experiment": name,
            "feature": feature_names(fitted, "decorrelate"),
            "importance": selector.estimator_.feature_importances_,
            "selected": selector.get_support(),
        })
        frame = frame.sort_values("importance", ascending=False, ignore_index=True)
        frame.insert(3, "rank", range(1, len(frame) + 1))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def multicollinearity_table(X, y) -> pd.DataFrame:
    """상관 필터로 빠진 특성 (train 전체 기준). kept_with = 남은 쪽, r = 상관계수"""
    rows, seen = [], {}
    for _, name, cfg in experiment_plan():
        if cfg.corr_threshold is None:
            continue
        # 같은 결과는 한 번만 계산
        key = replace(cfg, top_n=None)
        if key in seen:
            seen[key].append(name)
            continue
        seen[key] = [name]
        fitted = _fit_until(cfg, "decorrelate", X, y)
        flt = fitted.named_steps["decorrelate"]
        names = feature_names(fitted, "preprocess")
        for dropped, partner, r in flt.dropped_:
            rows.append({"key": key, "dropped": names[dropped], "kept_with": names[partner], "r": r,
                         "dropped_target_r": flt.target_corr_[dropped],
                         "kept_target_r": flt.target_corr_[partner],
                         "n_before": len(names), "n_after": int(flt.support_.sum())})
    columns = ["experiments", "dropped", "kept_with", "r", "dropped_target_r", "kept_target_r", "n_before", "n_after"]
    if not rows:
        return pd.DataFrame(columns=columns)
    table = pd.DataFrame(rows)
    table.insert(0, "experiments", [", ".join(seen[k]) for k in table.pop("key")])
    return table[columns]


def feature_correlation(X, y) -> pd.DataFrame:
    """기준 구성 전처리 후 특성 간 상관계수 (train 전체)"""
    fitted = _fit_until(REF, "scale", X, y)
    values = fitted.transform(X)
    return pd.DataFrame(values, columns=feature_names(fitted, "preprocess")).corr()
