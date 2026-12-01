"""(선택) FLAML AutoML 비교

requirements-extra.txt 설치 필요, run_final.py 실행 후 실행
탐색은 시간 대신 횟수(max_iter)로 제한
결과: results/automl.csv, results/automl_best_config.json
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import pandas as pd

from fe import final
from fe.data import DATA_PATH, RESULTS_DIR, SEED, load_raw, setup_console, split
from fe.experiments import N_SPLITS
from fe.features import CAT_DERIVED, add_features

DROP_COLUMNS = ["PassengerId", "Name", "Ticket", "Cabin"]  # 모델에 안 쓰는 컬럼
CATEGORY_COLUMNS = ["Sex", "Embarked", *CAT_DERIVED]


def prepare(X: pd.DataFrame) -> pd.DataFrame:
    """파생변수 추가, 문자열 컬럼은 category로 변환"""
    out = add_features(X).drop(columns=DROP_COLUMNS)
    for col in CATEGORY_COLUMNS:
        out[col] = out[col].astype("category")
    return out


def run(data: Path = DATA_PATH, out: Path = RESULTS_DIR, max_iter: int = 100) -> pd.DataFrame:
    """AutoML 실행 후 Tuned 결과와 함께 반환"""
    from flaml import AutoML  # 선택 패키지

    final_path = out / "final_test.csv"
    if not final_path.exists():
        raise FileNotFoundError(f"{final_path} 파일이 없습니다. 최종 평가(run_final.py)를 먼저 실행하세요.")
    df = load_raw(data)
    X_train, X_test, y_train, y_test = split(df)

    automl = AutoML()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 수렴 경고 숨김
        # 멀티스레드로 돌리면 sklearn 경고가 대량으로 출력돼서 n_jobs=1
        automl.fit(prepare(X_train), y_train, task="classification", metric="roc_auc", eval_method="cv",
                   n_splits=N_SPLITS, max_iter=max_iter, time_budget=None, seed=SEED, n_jobs=1, verbose=0)

    row = {"config": "AutoML (FLAML)", "model": automl.best_estimator, "cv_roc_auc": 1 - automl.best_loss,
           **{f"test_{k}": v for k, v in final.test_scores(automl, prepare(X_test), y_test).items()}}
    pd.DataFrame([row]).to_csv(out / "automl.csv", index=False)
    best = {"estimator": automl.best_estimator, "config": automl.best_config, "max_iter": max_iter}
    (out / "automl_best_config.json").write_text(json.dumps(best, indent=2, default=str), encoding="utf-8")

    tuned = pd.read_csv(final_path)
    return pd.concat([tuned[tuned["config"] == "Tuned"], pd.DataFrame([row])], ignore_index=True)


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description="과제3 AutoML 비교(선택)")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="train.csv 경로")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="표 저장 폴더(final_test.csv가 있는 곳)")
    parser.add_argument("--max-iter", type=int, default=100, help="AutoML이 시도할 모델 수")
    args = parser.parse_args()

    try:
        table = run(args.data, args.out, args.max_iter)
    except ImportError:
        raise SystemExit("flaml 패키지가 없습니다. pip install -r requirements-extra.txt 후 다시 실행하세요.") from None
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from None
    print("[직접 구성한 파이프라인(Tuned) vs AutoML: 같은 test 데이터]")
    print("참고: cv_roc_auc는 AutoML이 자체 fold로 계산한 값이라 다른 행과 fold가 다르다. 비교는 test 점수로 한다.")
    print(table.round(4).to_string(index=False))
    print(f"\nAutoML이 고른 모델: {table.iloc[-1]['model']}\n표 저장: {args.out}")


if __name__ == "__main__":
    main()
