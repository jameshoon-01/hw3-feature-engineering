"""데이터 로드, 검증, 분할 및 공통 상수"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.2  # test 비율

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

TARGET = "Survived"
EXPECTED_COLUMNS = [
    "PassengerId", "Survived", "Pclass", "Name", "Sex", "Age",
    "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked",
]

# 모델에 넣는 원본 컬럼 (Pclass는 등급이라 수치형으로 사용)
# Name, Cabin은 파생변수 만들 때만 사용
NUM_RAW = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CAT_RAW = ["Sex", "Embarked"]

# 결측이 있는 컬럼 (Base에서는 사용 안 함)
COLS_WITH_NA = ["Age", "Embarked"]


def setup_console() -> None:
    """윈도우 콘솔에서 한글 출력 때문에 멈추지 않게"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def load_raw(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """train.csv 읽고 형식 확인"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 파일이 없습니다. Kaggle Titanic 대회의 train.csv를 data/ 폴더에 넣어 주세요."
        )
    df = pd.read_csv(path)
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    """컬럼, 타깃 값, 결측 위치가 예상과 다르면 에러"""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"필요한 컬럼이 없습니다: {missing}")

    if df[TARGET].isna().any() or not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"타깃 {TARGET}는 결측 없이 0/1이어야 합니다.")

    with_na = sorted(c for c in NUM_RAW + CAT_RAW if df[c].isna().any())
    if with_na != sorted(COLS_WITH_NA):
        raise ValueError(
            f"결측이 있는 입력 컬럼이 전제와 다릅니다: 실제 {with_na}, 전제 {sorted(COLS_WITH_NA)}. "
            "fe/data.py의 COLS_WITH_NA를 데이터에 맞게 고치세요."
        )


def split(df: pd.DataFrame):
    """train/test 층화 분할 (X_train, X_test, y_train, y_test)"""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
