"""그래프 공통 스타일과 함수 (그래프 글자는 영어로)"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없이 파일로 저장

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#ffffff"
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MUTED = "#c2c2c2"
TINT = "#cce3fd"

SERIES = ["#257de0", "#f47230", "#00b894"]  # 모델별 색
MODEL_COLORS = {"LR": SERIES[0], "RF": SERIES[1]}
# 연속값용 (파랑 계열)
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_ramp", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
# 상관계수용 (음수 파랑, 양수 빨강)
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#257de0", "#efefef", "#ec4647"])


def use_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_SOFT, "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
        "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 8,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def label_bars(ax, bars, labels) -> None:
    """막대 끝에 값 표시"""
    ax.bar_label(bars, labels=labels, padding=3, color=INK, fontsize=9,
                 bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.0})


def dot_interval(ax, data, x: str, order: list, y: str, err: str, hue: str = "model", hue_order=("LR", "RF")):
    """모델별 평균(점)과 표준편차(세로선)"""
    offsets = np.linspace(-0.12, 0.12, len(hue_order)) if len(hue_order) > 1 else [0.0]
    for offset, level in zip(offsets, hue_order):
        sub = data[data[hue] == level].set_index(x).reindex(order)
        ax.errorbar(
            np.arange(len(order)) + offset, sub[y], yerr=sub[err], fmt="o", label=level,
            color=MODEL_COLORS[level], ecolor=MODEL_COLORS[level], elinewidth=1.5,
            markersize=9, markeredgecolor=SURFACE, markeredgewidth=2,
        )
    ax.set_xticks(range(len(order)), order)
    ax.set_xlim(-0.6, len(order) - 0.4)
