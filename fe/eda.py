"""EDA (STEP 01~02) 표와 그래프"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import chi2_contingency

from fe import plots
from fe.data import TARGET
from fe.features import extract_title

# 컬럼 설명
COLUMN_INFO = {
    "PassengerId": "승객 번호(식별자)",
    "Survived": "생존 여부 (0 = 사망, 1 = 생존). 타깃",
    "Pclass": "객실 등급 (1 = 1등석, 2 = 2등석, 3 = 3등석)",
    "Name": "이름 ('성, 호칭. 이름' 형식)",
    "Sex": "성별 (male / female)",
    "Age": "나이",
    "SibSp": "함께 탑승한 형제자매/배우자 수",
    "Parch": "함께 탑승한 부모/자녀 수",
    "Ticket": "티켓 번호",
    "Fare": "운임",
    "Cabin": "객실 번호",
    "Embarked": "탑승 항구 (C = Cherbourg, Q = Queenstown, S = Southampton)",
}

NUMERIC = ["Age", "Fare", "SibSp", "Parch"]
CATEGORICAL = ["Sex", "Pclass", "Embarked"]
MISSING_TARGETS = ["Age", "Cabin"]            # 결측 패턴 확인
CHI_SQUARE = ["Sex", "Pclass", "Embarked", "Title"]  # 카이제곱 검정


# ---- 표

def column_table(df: pd.DataFrame) -> pd.DataFrame:
    """컬럼 설명, 타입, 고유값 수, 결측 수/비율"""
    return pd.DataFrame({
        "column": df.columns,
        "description": [COLUMN_INFO.get(c, "") for c in df.columns],
        "dtype": [str(t) for t in df.dtypes],
        "n_unique": [df[c].nunique() for c in df.columns],
        "n_missing": df.isna().sum().to_numpy(),
        "missing_pct": (df.isna().mean() * 100).to_numpy(),
    })


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """수치형 기술통계, 왜도, 첨도, IQR 이상치 수 (Q1 - 1.5IQR 미만, Q3 + 1.5IQR 초과)"""
    rows = []
    for col in NUMERIC:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n_outliers = int(((s < low) | (s > high)).sum())
        rows.append({
            "column": col, "count": len(s), "mean": s.mean(), "std": s.std(), "min": s.min(),
            "q1": q1, "median": s.median(), "q3": q3, "max": s.max(), "skew": s.skew(), "kurtosis": s.kurt(),
            "iqr_low": low, "iqr_high": high,
            "n_outliers": n_outliers, "outlier_pct": n_outliers / len(s) * 100,
        })
    return pd.DataFrame(rows)


def target_table(df: pd.DataFrame) -> pd.DataFrame:
    counts = df[TARGET].value_counts().sort_index()
    return pd.DataFrame({TARGET: counts.index, "n": counts.to_numpy(), "pct": counts.to_numpy() / len(df) * 100})


def survival_rates(df: pd.DataFrame) -> pd.DataFrame:
    """범주별 인원과 생존율"""
    frames = []
    for col in CATEGORICAL:
        g = df.groupby(col)[TARGET].agg(n="size", survival_rate="mean").reset_index()
        g = g.rename(columns={col: "value"})
        g.insert(0, "variable", col)
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def missing_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Age, Cabin 결측 비율을 Pclass, Sex, Survived별로 비교"""
    frames = []
    for col in MISSING_TARGETS:
        for by in ["Pclass", "Sex", TARGET]:
            g = df[col].isna().groupby(df[by]).agg(n="size", missing_rate="mean").reset_index()
            g = g.rename(columns={by: "value"})
            g.insert(0, "by", by)
            g.insert(0, "column", col)
            frames.append(g)
    return pd.concat(frames, ignore_index=True)


def chi_square_test(table: pd.DataFrame) -> dict:
    """카이제곱 독립성 검정 (연속성 보정 없음)과 Cramer's V"""
    chi2, p, dof, _ = chi2_contingency(table.to_numpy(), correction=False)
    n = table.to_numpy().sum()
    return {"chi2": chi2, "dof": dof, "p_value": p, "cramers_v": np.sqrt(chi2 / (n * (min(table.shape) - 1))),
            "n": int(n)}


def chi_square_table(df: pd.DataFrame) -> pd.DataFrame:
    """범주형 변수와 Survived의 카이제곱 검정 (결측 행은 제외)"""
    data = df.assign(Title=extract_title(df["Name"]))
    rows = []
    for col in CHI_SQUARE:
        table = pd.crosstab(data[col], data[TARGET])  # 결측은 자동 제외
        rows.append({"variable": col, "levels": table.shape[0], **chi_square_test(table)})
    return pd.DataFrame(rows).sort_values("chi2", ascending=False, ignore_index=True)


def correlation(df: pd.DataFrame) -> pd.DataFrame:
    """수치형 변수와 성별(Female = 1)의 상관계수"""
    numeric = df[[TARGET, "Pclass", "Age", "SibSp", "Parch", "Fare"]].copy()
    numeric["Female"] = (df["Sex"] == "female").astype(int)
    return numeric.corr()


# ---- 그래프

def plot_missing(columns: pd.DataFrame, path: Path) -> None:
    data = columns[columns["n_missing"] > 0].sort_values("missing_pct")
    fig, ax = plt.subplots(figsize=(6, 0.55 * len(data) + 1.3))
    bars = ax.barh(data["column"], data["missing_pct"], height=0.45, color=plots.SERIES[0])
    plots.label_bars(ax, bars, [f"{p:.1f}% ({n})" for p, n in zip(data["missing_pct"], data["n_missing"])])
    ax.set(title="Missing values by column", xlabel="Missing (%)", xlim=(0, 100))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    plots.save(fig, path)


def plot_histograms(df: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    skew = summary.set_index("column")["skew"]
    for ax, col in zip(axes.flat, NUMERIC):
        s = df[col].dropna()
        if col in ("SibSp", "Parch"):  # 이산형은 값마다 막대
            counts = s.astype(int).value_counts().sort_index()
            ax.bar(counts.index, counts.to_numpy(), width=0.4, color=plots.SERIES[0])
            ax.set_xticks(counts.index)
        else:
            ax.hist(s, bins=30, color=plots.SERIES[0], edgecolor=plots.SURFACE, linewidth=1)
        ax.set(title=f"{col}  (skew {skew[col]:.2f})", ylabel="Count")
    fig.suptitle("Distributions of numeric variables", x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    plots.save(fig, path)


def plot_boxplots(df: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(10, 4))
    info = summary.set_index("column")
    for ax, col in zip(axes, NUMERIC):
        ax.boxplot(
            df[col].dropna(), widths=0.45, patch_artist=True,
            boxprops={"facecolor": plots.TINT, "edgecolor": plots.SERIES[0]},
            medianprops={"color": plots.INK, "linewidth": 2},
            whiskerprops={"color": plots.SERIES[0]}, capprops={"color": plots.SERIES[0]},
            flierprops={"marker": "o", "markersize": 4, "markerfacecolor": plots.SERIES[0],
                        "markeredgecolor": plots.SURFACE, "alpha": 0.6},
        )
        ax.set_title(col)
        ax.set_xlabel(f"outliers: {int(info.loc[col, 'n_outliers'])} ({info.loc[col, 'outlier_pct']:.1f}%)")
        ax.set_xticks([])
    fig.suptitle("Boxplots and outliers (1.5 x IQR rule)", x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    plots.save(fig, path)


def plot_correlation(corr: pd.DataFrame, path: Path) -> None:
    # 아래 삼각형만
    values = corr.to_numpy()[1:, :-1].copy()
    n = len(values)
    values[np.triu_indices(n, k=1)] = np.nan
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(values, cmap=plots.DIVERGING, vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i + 1):
            color = plots.SURFACE if abs(values[i, j]) > 0.7 else plots.INK
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", color=color, fontsize=9)
    ax.set_xticks(range(n), corr.columns[:-1], rotation=45, ha="right")
    ax.set_yticks(range(n), corr.index[1:])
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color=plots.SURFACE, linewidth=2)  # 칸 사이 흰 선
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Pearson correlation")
    fig.colorbar(image, ax=ax, shrink=0.8, label="Correlation coefficient").outline.set_visible(False)
    plots.save(fig, path)


def plot_target(target: pd.DataFrame, path: Path) -> None:
    names = {0: "0 (Died)", 1: "1 (Survived)"}
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    bars = ax.bar([names[v] for v in target[TARGET]], target["n"], width=0.3, color=plots.SERIES[0])
    plots.label_bars(ax, bars, [f"{n} ({p:.1f}%)" for n, p in zip(target["n"], target["pct"])])
    ax.set(title="Target distribution (Survived)", ylabel="Count")
    ax.margins(y=0.12)
    plots.save(fig, path)


def plot_survival_rates(rates: pd.DataFrame, overall: float, path: Path) -> None:
    fig, axes = plt.subplots(1, len(CATEGORICAL), figsize=(10, 3.8), sharey=True)
    for ax, col in zip(axes, CATEGORICAL):
        data = rates[rates["variable"] == col]
        bars = ax.bar(data["value"].astype(str), data["survival_rate"] * 100, width=0.4, color=plots.SERIES[0])
        plots.label_bars(ax, bars, [f"{r * 100:.1f}%\n(n={n})" for r, n in zip(data["survival_rate"], data["n"])])
        ax.axhline(overall * 100, color=plots.INK_SOFT, linewidth=1)  # 전체 생존율
        ax.set(title=f"Survival rate by {col}", ylim=(0, 100))
    axes[0].set_ylabel("Survival rate (%)")
    fig.tight_layout()
    # 범례는 아래쪽에
    reference = Line2D([], [], color=plots.INK_SOFT, linewidth=1)
    fig.legend([reference], [f"Overall survival rate ({overall * 100:.1f}%)"], loc="upper center",
               bbox_to_anchor=(0.5, 0.02), labelcolor=plots.INK_SOFT)
    plots.save(fig, path)
