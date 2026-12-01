"""STEP 01~02: 데이터 확인과 EDA

실행: python run_eda.py
결과: results/eda_*.csv, figures/eda_*.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

from fe import eda, plots
from fe.data import DATA_PATH, FIGURES_DIR, RESULTS_DIR, TARGET, load_raw, setup_console


def run(data: Path = DATA_PATH, out: Path = RESULTS_DIR, figures: Path = FIGURES_DIR) -> dict:
    """EDA 실행, 표들을 dict로 반환"""
    df = load_raw(data)
    tables = {
        "data": df,
        "columns": eda.column_table(df),
        "numeric": eda.numeric_summary(df),
        "target": eda.target_table(df),
        "survival_rates": eda.survival_rates(df),
        "chi_square": eda.chi_square_table(df),
        "missing_rates": eda.missing_rates(df),
        "correlation": eda.correlation(df),
    }

    out.mkdir(parents=True, exist_ok=True)
    # 엑셀에서 한글 안 깨지게 utf-8-sig
    tables["columns"].to_csv(out / "eda_columns.csv", index=False, encoding="utf-8-sig")
    for name in ("numeric", "target", "survival_rates", "chi_square", "missing_rates"):
        tables[name].to_csv(out / f"eda_{name}.csv", index=False)
    tables["correlation"].to_csv(out / "eda_correlation.csv")

    plots.use_style()
    eda.plot_missing(tables["columns"], figures / "eda_1_missing.png")
    eda.plot_histograms(df, tables["numeric"], figures / "eda_2_histograms.png")
    eda.plot_boxplots(df, tables["numeric"], figures / "eda_3_boxplots.png")
    eda.plot_correlation(tables["correlation"], figures / "eda_4_correlation.png")
    eda.plot_target(tables["target"], figures / "eda_5_target.png")
    eda.plot_survival_rates(tables["survival_rates"], df[TARGET].mean(), figures / "eda_6_survival_rates.png")
    return tables


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description="과제3 탐색적 데이터 분석")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="train.csv 경로")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="표 저장 폴더")
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR, help="그림 저장 폴더")
    args = parser.parse_args()

    tables = run(args.data, args.out, args.figures)
    print(f"데이터 shape: {tables['data'].shape}")
    print("\n[컬럼별 자료형과 결측]")
    columns = tables["columns"][["column", "dtype", "n_unique", "n_missing", "missing_pct"]]
    print(columns.round(2).to_string(index=False))
    print("\n[타깃 분포]")
    print(tables["target"].round(2).to_string(index=False))
    print("\n[수치형 변수: 왜도, 첨도, IQR 기준 이상치]")
    print(tables["numeric"][["column", "mean", "median", "skew", "kurtosis", "n_outliers", "outlier_pct"]]
          .round(2).to_string(index=False))
    print("\n[범주형 변수와 생존의 카이제곱 검정]")
    print(tables["chi_square"].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\n표 저장: {args.out}\n그림 저장: {args.figures}")


if __name__ == "__main__":
    main()
