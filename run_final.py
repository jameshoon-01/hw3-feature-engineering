"""STEP 05: GridSearchCV, test 평가, 혼동 행렬, 변수 중요도, SHAP

run_experiments.py 실행 후 실행 (results/summary.csv 필요)
실행: python run_final.py [--quick]
결과: results/final_*.csv, figures/final_*.png
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from fe import final, plots
from fe.data import DATA_PATH, FIGURES_DIR, RESULTS_DIR, load_raw, setup_console, split
from fe.experiments import N_REPEATS, make_cv
from fe.pipeline import MODEL_NAMES


def run(data: Path = DATA_PATH, out: Path = RESULTS_DIR, figures: Path = FIGURES_DIR, n_repeats: int = N_REPEATS,
        n_jobs: int = -1, log=print) -> dict:
    """최종 평가 실행, 표들을 dict로 반환"""
    summary_path = out / "summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} 파일이 없습니다. 비교 실험(run_experiments.py)을 먼저 실행하세요.")
    summary = pd.read_csv(summary_path)

    df = load_raw(data)
    X_train, X_test, y_train, y_test = split(df)
    cv = make_cv(n_repeats)
    started = time.time()

    # 1) 하이퍼파라미터 탐색 (train만 사용)
    searches = {}
    for model_name in MODEL_NAMES:
        searches[model_name] = final.grid_search(model_name, X_train, y_train, cv, n_jobs)
        log(f"[GridSearchCV] {model_name}: 최고 ROC-AUC {searches[model_name].best_score_:.4f}")
    tables = {
        "gridsearch": pd.concat([final.grid_table(m, searches[m]) for m in MODEL_NAMES], ignore_index=True),
        "ladder": final.ladder_table(summary, searches),
    }

    # 2) test 평가
    tables["test"], fitted = final.final_test_table(searches, summary, X_train, y_train, X_test, y_test)
    tables["confusion"] = final.confusion_table(fitted, X_test, y_test)
    tables["permutation_importance"] = final.permutation_table(fitted, X_test, y_test, n_jobs)

    plots.use_style()
    final.plot_roc(fitted, X_test, y_test, figures / "final_1_roc.png")
    final.plot_permutation(tables["permutation_importance"], figures / "final_2_permutation_importance.png")
    final.plot_confusion(tables["confusion"], figures / "final_4_confusion.png")

    # 3) SHAP (선택)
    try:
        shap_table, shap_values, transformed = final.shap_table(fitted[("Tuned", "RF")], X_test)
    except ImportError:
        log("\nshap 패키지가 없어 SHAP 분석을 건너뜁니다. (pip install -r requirements-extra.txt)")
    else:
        tables["shap"] = shap_table
        final.plot_shap(shap_values, transformed, figures / "final_3_shap.png")

    for name, table in tables.items():
        encoding = "utf-8-sig" if name == "ladder" else "utf-8"  # 한글 들어간 표는 utf-8-sig
        table.to_csv(out / f"final_{name}.csv", index=False, encoding=encoding)
    log(f"\n최종 평가 {time.time() - started:.0f}초 걸림.")
    return tables


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description="과제3 최종 평가")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="train.csv 경로")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="표 저장 폴더(summary.csv가 있는 곳)")
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR, help="그림 저장 폴더")
    parser.add_argument("--repeats", type=int, default=N_REPEATS, help="5-fold 반복 횟수")
    parser.add_argument("--quick", action="store_true", help="반복 1회로 빠르게 동작만 확인")
    parser.add_argument("--n-jobs", type=int, default=-1, help="병렬 작업 수 (문제가 생기면 1)")
    args = parser.parse_args()

    try:
        tables = run(args.data, args.out, args.figures, 1 if args.quick else args.repeats, args.n_jobs)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from None

    grid = tables["gridsearch"]
    print("\n[탐색 결과: 모델별 최고 조합]")
    print(grid[grid["rank"] == 1][["model", "params", "roc_auc_mean", "roc_auc_std", "gap_roc_auc"]]
          .round(4).to_string(index=False))
    print("\n[단계별 교차검증 점수]")
    print(tables["ladder"].round(4).to_string(index=False))
    print("\n[hold-out test 점수]")
    print(tables["test"].round(4).to_string(index=False))
    print("\n[혼동 행렬 (tuned, test)]")
    print(tables["confusion"].round(4).to_string(index=False))
    print(f"\n표 저장: {args.out}, 그림 저장: {args.figures}")


if __name__ == "__main__":  # Windows 병렬 실행용
    main()
