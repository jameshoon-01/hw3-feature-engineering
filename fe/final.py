"""최종 평가: GridSearchCV, test 평가, 변수 중요도, SHAP

test 데이터는 여기서만 사용 (구성 선택은 교차검증 점수로)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from fe import plots
from fe.analysis import PRIMARY
from fe.data import CAT_RAW, NUM_RAW, SEED
from fe.experiments import BASE, METRICS, REF, SCORING
from fe.pipeline import MODEL_NAMES, build_pipeline, feature_names, make_model

# 탐색 범위 (기준 구성에서 시작)
GRIDS = {
    "LR": {
        "preprocess__num__strategy": ["mean", "median"],                   # 수치형 결측 대치
        "scale": [StandardScaler(), MinMaxScaler(), RobustScaler()],       # 스케일러
        "model__C": [0.01, 0.1, 1, 10],                                    # 규제 강도의 역수
    },
    "RF": {
        "model__max_depth": [3, 5, 7, None],      # None = 제한 없음
        "model__min_samples_leaf": [1, 3, 5],     # 리프 노드 최소 샘플 수
        "model__max_features": ["sqrt", 0.5],     # 분할할 때 볼 변수 비율
    },
}
PARAM_NAMES = {"preprocess__num__strategy": "imputer", "scale": "scaler"}

# 순열 중요도를 볼 원본 컬럼 (Name -> Title, Cabin -> HasCabin)
USED_RAW_COLUMNS = NUM_RAW + CAT_RAW + ["Name", "Cabin"]


def grid_search(model_name: str, X, y, cv, n_jobs: int = -1) -> GridSearchCV:
    """GridSearchCV (다른 실험과 같은 fold, ROC-AUC 기준으로 refit)"""
    pipe = build_pipeline(REF, make_model(model_name))
    search = GridSearchCV(pipe, GRIDS[model_name], scoring=SCORING, refit=PRIMARY, cv=cv,
                          return_train_score=True, n_jobs=n_jobs)
    return search.fit(X, y)


def _param_text(params: dict) -> str:
    parts = []
    for key, value in params.items():
        name = PARAM_NAMES.get(key, key.split("__")[-1])
        shown = value if value is None or isinstance(value, (str, int, float)) else type(value).__name__
        parts.append(f"{name}={shown}")
    return ", ".join(parts)


def grid_table(model_name: str, search: GridSearchCV) -> pd.DataFrame:
    """탐색 결과 표 (순위순)"""
    res = search.cv_results_
    table = pd.DataFrame({"model": model_name, "params": [_param_text(p) for p in res["params"]]})
    table["rank"] = res[f"rank_test_{PRIMARY}"]
    for m in METRICS:
        table[f"{m}_mean"] = res[f"mean_test_{m}"]
    table[f"{PRIMARY}_std"] = res[f"std_test_{PRIMARY}"]
    table[f"{PRIMARY}_train"] = res[f"mean_train_{PRIMARY}"]
    table[f"gap_{PRIMARY}"] = table[f"{PRIMARY}_train"] - table[f"{PRIMARY}_mean"]
    return table.sort_values("rank", ignore_index=True)


def test_scores(pipe, X_test, y_test) -> dict:
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
    }


def final_test_table(searches: dict, summary: pd.DataFrame, X_train, y_train, X_test, y_test):
    """Base, 기준 구성, 튜닝 모델의 test 평가. (표, fit된 모델) 반환"""
    cv_auc = summary.drop_duplicates(["config_id", "model"]).set_index(["config_id", "model"])[f"{PRIMARY}_mean"]
    rows, fitted = [], {}
    for model_name in MODEL_NAMES:
        candidates = {
            "Base": (build_pipeline(BASE, make_model(model_name)).fit(X_train, y_train),
                     cv_auc[(BASE.config_id, model_name)]),
            "Reference": (build_pipeline(REF, make_model(model_name)).fit(X_train, y_train),
                          cv_auc[(REF.config_id, model_name)]),
            "Tuned": (searches[model_name].best_estimator_, searches[model_name].best_score_),
        }
        for config, (pipe, cv_score) in candidates.items():
            fitted[(config, model_name)] = pipe
            rows.append({"config": config, "model": model_name, f"cv_{PRIMARY}": cv_score,
                         **{f"test_{k}": v for k, v in test_scores(pipe, X_test, y_test).items()}})
    return pd.DataFrame(rows), fitted


def ladder_table(summary: pd.DataFrame, searches: dict) -> pd.DataFrame:
    """단계별 교차검증 점수 (Base -> 전처리 -> 파생변수 -> 선택 / 탐색)"""
    s = summary.set_index(["group", "experiment", "model"])
    rows = []
    for model_name in MODEL_NAMES:
        selection = summary[(summary["group"] == "E") & (summary["experiment"] != "selection=none")
                            & (summary["model"] == model_name)]
        best_selection = selection.loc[selection[f"{PRIMARY}_mean"].idxmax()]
        search = searches[model_name]
        steps = [
            ("1. Base", s.loc[("F", "Base", model_name)]),
            ("2. 결측 처리 + 인코딩 + 스케일링", s.loc[("D", "derived=X", model_name)]),
            ("3. 2 + 파생변수 (기준 구성)", s.loc[("D", "derived=O", model_name)]),
            (f"4. 3 + 변수 선택 ({best_selection['experiment']})", best_selection),
        ]
        for step, r in steps:
            rows.append({"step": step, "model": model_name, "roc_auc": r["roc_auc_mean"],
                         "accuracy": r["accuracy_mean"], "gap_roc_auc": r["gap_roc_auc"]})
        best = search.best_index_
        res = search.cv_results_
        rows.append({
            "step": "5. 3 + 하이퍼파라미터 탐색", "model": model_name,
            "roc_auc": res["mean_test_roc_auc"][best], "accuracy": res["mean_test_accuracy"][best],
            "gap_roc_auc": res["mean_train_roc_auc"][best] - res["mean_test_roc_auc"][best],
        })
    return pd.DataFrame(rows)


def confusion_table(fitted: dict, X_test, y_test) -> pd.DataFrame:
    """튜닝 모델의 test 혼동 행렬 (1 = 생존)"""
    rows = []
    for model_name in MODEL_NAMES:
        pred = fitted[("Tuned", model_name)].predict(X_test)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        rows.append({"model": model_name, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                     "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0})
    return pd.DataFrame(rows)


def permutation_table(fitted: dict, X_test, y_test, n_jobs: int = -1) -> pd.DataFrame:
    """순열 중요도: 원본 컬럼을 섞었을 때 test ROC-AUC 감소량 (파생변수 효과 포함)"""
    frames = []
    for model_name in MODEL_NAMES:
        result = permutation_importance(fitted[("Tuned", model_name)], X_test, y_test, scoring=PRIMARY,
                                        n_repeats=30, random_state=SEED, n_jobs=n_jobs)
        frame = pd.DataFrame({"model": model_name, "feature": X_test.columns,
                              "importance": result.importances_mean, "std": result.importances_std})
        frames.append(frame[frame["feature"].isin(USED_RAW_COLUMNS)])
    return pd.concat(frames, ignore_index=True)


def shap_table(pipe, X) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """RF의 SHAP 값 (생존 클래스 기준). (평균 |SHAP| 표, SHAP 값, 입력 행렬) 반환"""
    import shap  # 선택 패키지

    transformed = pd.DataFrame(pipe[:-1].transform(X), columns=feature_names(pipe))
    values = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(transformed)
    if isinstance(values, list):  # shap 구버전
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:          # shap 신버전
        values = values[:, :, 1]
    table = pd.DataFrame({"feature": transformed.columns, "mean_abs_shap": np.abs(values).mean(axis=0)})
    return table.sort_values("mean_abs_shap", ascending=False, ignore_index=True), values, transformed


# ---- 그래프

def plot_roc(fitted: dict, X_test, y_test, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=plots.AXIS, linewidth=1)  # 대각선 (랜덤 예측)
    for model_name in MODEL_NAMES:
        proba = fitted[("Tuned", model_name)].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, color=plots.MODEL_COLORS[model_name],
                label=f"{model_name} (AUC {roc_auc_score(y_test, proba):.3f})")
    ax.set(title="ROC curves on the hold-out test set (tuned models)", xlabel="False positive rate",
           ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(axis="x", visible=True)
    ax.legend(loc="lower right")
    plots.save(fig, path)


def plot_confusion(table: pd.DataFrame, path: Path) -> None:
    """혼동 행렬 그래프 (개수, 행 비율)"""
    fig, axes = plt.subplots(1, len(table), figsize=(4.2 * len(table), 3.8))
    for ax, (_, r) in zip(np.atleast_1d(axes), table.iterrows()):
        matrix = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(matrix, cmap=plots.SEQUENTIAL, vmin=0, vmax=matrix.sum())
        for i in range(2):
            for j in range(2):
                share = matrix[i, j] / matrix[i].sum() if matrix[i].sum() else 0
                color = plots.SURFACE if matrix[i, j] > 0.45 * matrix.sum() else plots.INK
                ax.text(j, i, f"{matrix[i, j]}\n({share:.0%} of row)", ha="center", va="center", color=color)
        ax.set_xticks([0, 1], ["Pred 0 (Died)", "Pred 1 (Survived)"])
        ax.set_yticks([0, 1], ["True 0 (Died)", "True 1 (Survived)"])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{r['model']} (tuned)")
    fig.suptitle("Confusion matrices on the hold-out test set", x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    plots.save(fig, path)


def plot_permutation(table: pd.DataFrame, path: Path) -> None:
    order = table.groupby("feature")["importance"].mean().sort_values().index
    fig, axes = plt.subplots(1, len(MODEL_NAMES), figsize=(10, 4.2), sharey=True, sharex=True)
    for ax, model_name in zip(axes, MODEL_NAMES):
        data = table[table["model"] == model_name].set_index("feature").reindex(order)
        ax.barh(order, data["importance"], xerr=data["std"], height=0.5, color=plots.MODEL_COLORS[model_name],
                error_kw={"ecolor": plots.INK_SOFT, "elinewidth": 1})
        ax.axvline(0, color=plots.AXIS, linewidth=0.8)
        ax.set(title=f"{model_name} (tuned)", xlabel="Drop in test ROC-AUC when shuffled")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
    fig.suptitle("Permutation importance of the original columns", x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    plots.save(fig, path)


def plot_shap(values: np.ndarray, transformed: pd.DataFrame, path: Path) -> None:
    import shap

    shap.summary_plot(values, transformed, show=False, plot_size=(7, 5))
    fig = plt.gcf()
    fig.axes[0].set_title("SHAP values, tuned random forest (test set)")
    plots.save(fig, path)
