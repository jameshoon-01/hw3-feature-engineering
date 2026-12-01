"""STEP 03~04: 비교 실험 (F, A~E)

python run_experiments.py                전체 실행
python run_experiments.py --quick        반복 1회로 빠르게 확인
python run_experiments.py --report-only  저장된 결과로 표/그래프만 다시 만들기

결과: results/summary.csv, folds.csv, comparisons.csv, report_tables.md 등, figures/exp_*.png
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from fe.analysis import write_report_assets
from fe.data import DATA_PATH, FIGURES_DIR, RESULTS_DIR, SEED, TEST_SIZE, load_raw, setup_console, split
from fe.experiments import (
    N_REPEATS,
    N_SPLITS,
    feature_correlation,
    importance_table,
    multicollinearity_table,
    run_all,
)
from fe.pipeline import MODEL_NAMES

TABLE_F_COLUMNS = [
    "experiment", "model", "imputer", "encoder", "scaler", "corr", "top_n", "derived", "n_features",
    "accuracy_mean", "precision_mean", "recall_mean", "f1_mean", "roc_auc_mean", "gap_accuracy",
]


def run(data: Path = DATA_PATH, out: Path = RESULTS_DIR, models=MODEL_NAMES, n_repeats: int = N_REPEATS,
        n_jobs: int = -1, log=print) -> dict:
    """실험 실행 후 결과 저장"""
    df = load_raw(data)
    X_train, X_test, y_train, y_test = split(df)
    log(f"데이터 {df.shape} -> train {X_train.shape}, test {X_test.shape}")
    log(f"타깃 1의 비율: train {y_train.mean():.3f}, test {y_test.mean():.3f}")
    log(f"교차검증: {N_SPLITS}-fold x {n_repeats}회 반복, 모델 {list(models)}\n")

    started = time.time()
    summary, folds = run_all(X_train, y_train, models=models, n_repeats=n_repeats, n_jobs=n_jobs, log=log)
    tables = {
        "summary": summary,
        "folds": folds,
        "feature_importance": importance_table(X_train, y_train),
        "multicollinearity": multicollinearity_table(X_train, y_train),
    }
    correlation = feature_correlation(X_train, y_train)
    elapsed = time.time() - started

    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    correlation.to_csv(out / "feature_correlation.csv")
    tables["feature_correlation"] = correlation
    info = {
        "data_shape": list(df.shape),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "seed": SEED,
        "test_size": TEST_SIZE,
        "cv": f"RepeatedStratifiedKFold(n_splits={N_SPLITS}, n_repeats={n_repeats})",
        "models": list(models),
        "elapsed_seconds": round(elapsed, 1),
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(f"\n실험 {elapsed:.0f}초 걸림.")
    return tables


def report(out: Path = RESULTS_DIR, figures: Path = FIGURES_DIR) -> pd.DataFrame:
    """저장된 결과로 비교 표와 그래프 만들기"""
    summary = pd.read_csv(out / "summary.csv")
    write_report_assets(summary, pd.read_csv(out / "folds.csv"), pd.read_csv(out / "feature_importance.csv"),
                        out, figures)
    return summary


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description="과제3 비교 실험 실행")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="train.csv 경로")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="표 저장 폴더")
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR, help="그림 저장 폴더")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--repeats", type=int, default=N_REPEATS, help="5-fold 반복 횟수")
    parser.add_argument("--quick", action="store_true", help="반복 1회로 빠르게 동작만 확인")
    parser.add_argument("--report-only", action="store_true", help="저장된 결과로 표/그림만 다시 만든다")
    parser.add_argument("--n-jobs", type=int, default=-1, help="병렬 작업 수 (문제가 생기면 1)")
    args = parser.parse_args()

    if not args.report_only:
        run(args.data, args.out, args.models, 1 if args.quick else args.repeats, args.n_jobs)
    summary = report(args.out, args.figures)

    print("\n[필수 비교표 F]")
    print(summary.loc[summary["group"] == "F", TABLE_F_COLUMNS].round(4).to_string(index=False))
    print(f"\n표 저장: {args.out}\n그림 저장: {args.figures}")


if __name__ == "__main__":  # Windows 병렬 실행용
    main()
