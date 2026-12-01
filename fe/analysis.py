"""실험 결과 비교 (보정 t-검정)와 보고서용 표, 그래프"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy import stats

from fe import plots
from fe.experiments import BASE, N_SPLITS, REF

PRIMARY = "roc_auc"  # 주 지표
COMPARE_METRICS = ["roc_auc", "accuracy", "f1"]

# 비교 기준: F는 Base, 나머지는 기준 구성(REF)
BASELINES = {"F": BASE.config_id, "A": REF.config_id, "B": REF.config_id,
             "C": REF.config_id, "D": REF.config_id, "E": REF.config_id}

GROUP_TITLES = {
    "A": "A. Imputation (3-1)", "B": "B. Encoding (3-2)", "C": "C. Scaling (3-3)",
    "D": "D. Derived features (3-4)", "E": "E. Feature selection (STEP 04)",
}
SETTING_NAMES = {
    "none": "없음", "mean": "Mean", "median": "Median", "most_frequent": "Most Frequent",
    "median+flag": "Median + 결측 플래그",
    "onehot": "One-Hot", "ordinal": "Label", "standard": "Standard", "minmax": "MinMax", "robust": "Robust",
}


def corrected_ttest(diff, test_train_ratio: float = 1 / (N_SPLITS - 1)) -> tuple[float, float]:
    """반복 교차검증 점수 차이의 보정 t-검정 (Nadeau & Bengio, 2003), (t, p) 반환

    fold끼리 학습 데이터가 겹쳐서 일반 t-검정은 p값이 너무 작게 나온다.
    분산에 (1/n + n_test/n_train)을 곱해서 보정 (5-fold면 1/4)
    """
    diff = np.asarray(diff, dtype=float)
    n = len(diff)
    mean, var = diff.mean(), diff.var(ddof=1)
    if var == 0:  # 모든 fold에서 차이가 같은 경우
        return (0.0, 1.0) if mean == 0 else (float(np.sign(mean) * np.inf), 0.0)
    t = mean / np.sqrt(var * (1 / n + test_train_ratio))
    return float(t), float(2 * stats.t.sf(abs(t), df=n - 1))


def comparisons(summary: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """실험/모델/지표별 평균, 표준편차, 기준 대비 차이(같은 fold끼리), p값"""
    scores = folds.set_index(["config_id", "model", "fold"]).sort_index()
    rows = []
    for _, r in summary.iterrows():
        baseline_id = BASELINES[r["group"]]
        for metric in COMPARE_METRICS:
            own = scores.loc[(r["config_id"], r["model"]), metric]
            base = scores.loc[(baseline_id, r["model"]), metric]
            _, p = corrected_ttest((own - base).to_numpy())
            rows.append({
                "group": r["group"], "experiment": r["experiment"], "model": r["model"], "metric": metric,
                "mean": own.mean(), "std": own.std(ddof=1),
                "is_baseline": r["config_id"] == baseline_id,
                "diff_vs_baseline": own.mean() - base.mean(), "p_value": p,
            })
    return pd.DataFrame(rows)


# ---- 보고서용 표 (markdown)

def _markdown(rows: list[dict]) -> str:
    header = list(rows[0])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(r[h]) for h in header) + " |" for r in rows]
    return "\n".join(lines)


def _pm(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}"


def _diff(row: pd.Series) -> tuple[str, str]:
    if row["is_baseline"]:
        return "(기준)", ""
    p = "<0.001" if row["p_value"] < 0.001 else f"{row['p_value']:.3f}"
    return f"{row['diff_vs_baseline']:+.3f}", p


def _selection_text(r: pd.Series) -> str:
    parts = []
    if str(r["corr"]) != "none":
        parts.append(f"상관>={r['corr']} 제거")
    if str(r["top_n"]) != "all":
        parts.append(f"상위 {r['top_n']}")
    return "X" if not parts else "O (" + " + ".join(parts) + ")"


def report_tables(summary: pd.DataFrame, comp: pd.DataFrame, multicollinearity: pd.DataFrame | None = None) -> str:
    """결과 표를 markdown으로"""
    comp = comp.set_index(["group", "experiment", "model", "metric"])
    out = ["# 실험 결과 표", "",
           "- 값은 train 데이터에서 5-fold x 반복 교차검증한 검증 점수의 평균 ± 표준편차",
           "- 차이 = 기준 구성 대비 평균 차이(같은 fold끼리 짝지음), p = 보정 대응표본 t-검정(양측)",
           "- 격차 = train 점수 - 검증 점수", ""]

    out += ["## F. 필수 비교표", ""]
    rows = []
    for _, r in summary[summary["group"] == "F"].iterrows():
        diff, p = _diff(comp.loc[("F", r["experiment"], r["model"], PRIMARY)])
        rows.append({
            "실험": r["experiment"],
            "결측 처리": SETTING_NAMES[r["imputer"]], "인코딩": SETTING_NAMES[r["encoder"]],
            "스케일링": SETTING_NAMES[r["scaler"]],
            "변수 선택": _selection_text(r),
            "파생변수": r["derived"], "모델": r["model"], "변수 수": r["n_features"],
            "Accuracy": _pm(r["accuracy_mean"], r["accuracy_std"]),
            "Precision": _pm(r["precision_mean"], r["precision_std"]),
            "Recall": _pm(r["recall_mean"], r["recall_std"]),
            "F1": _pm(r["f1_mean"], r["f1_std"]),
            "ROC-AUC": _pm(r["roc_auc_mean"], r["roc_auc_std"]),
            "AUC 차이(Base 대비)": diff, "p": p,
            "격차(Accuracy)": f"{r['gap_accuracy']:.3f}",
        })
    out += [_markdown(rows), ""]

    for group, title in GROUP_TITLES.items():
        out += [f"## {title}", ""]
        rows = []
        for _, r in summary[summary["group"] == group].iterrows():
            auc_diff, auc_p = _diff(comp.loc[(group, r["experiment"], r["model"], "roc_auc")])
            acc_diff, acc_p = _diff(comp.loc[(group, r["experiment"], r["model"], "accuracy")])
            row = {
                "실험": r["experiment"], "모델": r["model"], "변수 수": r["n_features"],
                "ROC-AUC": _pm(r["roc_auc_mean"], r["roc_auc_std"]), "AUC 차이": auc_diff, "AUC p": auc_p,
                "Accuracy": _pm(r["accuracy_mean"], r["accuracy_std"]), "Acc 차이": acc_diff, "Acc p": acc_p,
                "F1": _pm(r["f1_mean"], r["f1_std"]),
                "격차(AUC)": f"{r['gap_roc_auc']:.3f}", "격차(Accuracy)": f"{r['gap_accuracy']:.3f}",
            }
            if group == "C":  # 스케일링은 LR 반복 횟수도 표시
                row["LR 반복 횟수"] = "" if pd.isna(r["lr_n_iter"]) else f"{r['lr_n_iter']:.0f}"
            rows.append(row)
        out += [_markdown(rows), ""]

    if multicollinearity is not None and len(multicollinearity):
        out += ["## 다중공선성 제거로 빠진 특성 (train 전체 기준)", "",
                "- r = 두 특성의 상관계수, 타깃 상관 = 각 특성과 Survived의 상관계수 절댓값(큰 쪽이 남음)", ""]
        rows = [{
            "실험": m["experiments"], "뺀 특성": m["dropped"], "남긴 특성": m["kept_with"], "r": f"{m['r']:.3f}",
            "뺀 특성의 타깃 상관": f"{m['dropped_target_r']:.3f}", "남긴 특성의 타깃 상관": f"{m['kept_target_r']:.3f}",
            "특성 수": f"{m['n_before']} -> {m['n_after']}",
        } for _, m in multicollinearity.iterrows()]
        out += [_markdown(rows), ""]
    return "\n".join(out)


# ---- 그래프

def _score_axis_label() -> str:
    return "ROC-AUC (mean ± SD across CV folds)"


def plot_required(summary: pd.DataFrame, path: Path) -> None:
    data = summary[summary["group"] == "F"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    plots.dot_interval(ax, data, "experiment", ["Base", "Exp-1", "Exp-2", "Exp-3"], "roc_auc_mean", "roc_auc_std")
    ax.set(title="Required comparison: Base vs Exp-1~3", ylabel=_score_axis_label())
    ax.legend(title="Model", loc="lower right")
    plots.save(fig, path)


def plot_factors(summary: pd.DataFrame, path: Path) -> None:
    """A~E 비교 그래프"""
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharey=True)
    for ax, (group, title) in zip(axes.flat, GROUP_TITLES.items()):
        data = summary[summary["group"] == group].copy()
        data["value"] = data["experiment"].str.split("=").str[1]
        order = list(dict.fromkeys(data["value"]))
        plots.dot_interval(ax, data, "value", order, "roc_auc_mean", "roc_auc_std")
        ax.set_title(title)
        if max(len(str(v)) for v in order) > 8:  # 긴 이름은 기울이기
            plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
    for ax in axes[:, 0]:
        ax.set_ylabel("ROC-AUC (mean ± SD)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].axis("off")  # 빈 칸에 범례
    axes.flat[-1].legend(handles, labels, title="Model", loc="center")
    fig.suptitle("One factor at a time, from the reference configuration", x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    plots.save(fig, path)


def plot_selection(summary: pd.DataFrame, path: Path) -> None:
    """변수 수에 따른 검증 점수와 gap"""
    data = summary[summary["group"] == "E"].sort_values("n_features")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    panels = [("roc_auc_mean", "Validation ROC-AUC"), ("gap_roc_auc", "Train - validation gap (ROC-AUC)")]
    for ax, (column, title) in zip(axes, panels):
        for model, sub in data.groupby("model"):
            ax.plot(sub["n_features"], sub[column], marker="o", color=plots.MODEL_COLORS[model], label=model,
                    markeredgecolor=plots.SURFACE, markeredgewidth=2, markersize=9)
        ax.set(title=title, xlabel="Number of features kept")
        ax.set_xticks(sorted(data["n_features"].unique()))
    axes[1].set_ylim(bottom=0)
    axes[0].legend(title="Model")
    fig.suptitle("Feature selection: score and overfitting", x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    plots.save(fig, path)


def plot_lr_iterations(summary: pd.DataFrame, path: Path) -> None:
    data = summary[(summary["group"] == "C") & (summary["model"] == "LR")]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    bars = ax.bar(data["scaler"], data["lr_n_iter"], width=0.35, color=plots.MODEL_COLORS["LR"])
    plots.label_bars(ax, bars, [f"{v:.0f}" for v in data["lr_n_iter"]])
    ax.set(title="Logistic regression: iterations until convergence", xlabel="Scaler",
           ylabel="Iterations (mean across CV folds)")
    ax.margins(y=0.12)
    plots.save(fig, path)


def plot_feature_correlation(corr: pd.DataFrame, path: Path) -> None:
    """특성 간 상관계수 히트맵 (|r| >= 0.5만 숫자 표시)"""
    values = corr.to_numpy()[1:, :-1].copy()
    n = len(values)
    values[np.triu_indices(n, k=1)] = np.nan
    fig, ax = plt.subplots(figsize=(9.5, 8.5))
    image = ax.imshow(values, cmap=plots.DIVERGING, vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i + 1):
            if abs(values[i, j]) >= 0.5:
                color = plots.SURFACE if abs(values[i, j]) > 0.7 else plots.INK
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", color=color, fontsize=7.5)
    ax.set_xticks(range(n), corr.columns[:-1], rotation=60, ha="right", fontsize=8.5)
    ax.set_yticks(range(n), corr.index[1:], fontsize=8.5)
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color=plots.SURFACE, linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Correlation between engineered features (|r| >= 0.5 labeled)")
    fig.colorbar(image, ax=ax, shrink=0.7, label="Correlation coefficient").outline.set_visible(False)
    plots.save(fig, path)


def plot_importance(importance: pd.DataFrame, experiment: str, path: Path) -> None:
    """RF 중요도 (선택된 변수는 색으로 표시)"""
    data = importance[importance["experiment"] == experiment].sort_values("importance")
    colors = [plots.SERIES[0] if s else plots.MUTED for s in data["selected"]]
    fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(data) + 1.4))
    ax.barh(data["feature"], data["importance"], height=0.55, color=colors)
    ax.set(title=f"Random forest importance ({experiment})", xlabel="Importance (mean decrease in impurity)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.legend(handles=[Patch(color=plots.SERIES[0], label="Selected"), Patch(color=plots.MUTED, label="Not selected")],
              loc="lower right")
    plots.save(fig, path)


def write_report_assets(summary: pd.DataFrame, folds: pd.DataFrame, importance: pd.DataFrame,
                        results_dir: Path, figures_dir: Path) -> None:
    """비교 표(csv, md)와 그래프 저장"""
    comp = comparisons(summary, folds)
    comp.to_csv(results_dir / "comparisons.csv", index=False)
    multi_path = results_dir / "multicollinearity.csv"
    multi = pd.read_csv(multi_path) if multi_path.exists() else None
    (results_dir / "report_tables.md").write_text(report_tables(summary, comp, multi), encoding="utf-8")

    plots.use_style()
    plot_required(summary, figures_dir / "exp_1_required.png")
    plot_factors(summary, figures_dir / "exp_2_factors.png")
    plot_selection(summary, figures_dir / "exp_3_selection.png")
    plot_lr_iterations(summary, figures_dir / "exp_4_lr_iterations.png")
    plot_importance(importance, "selection=corr+top8", figures_dir / "exp_5_importance.png")
    corr_path = results_dir / "feature_correlation.csv"
    if corr_path.exists():
        plot_feature_correlation(pd.read_csv(corr_path, index_col=0), figures_dir / "exp_6_feature_correlation.png")
