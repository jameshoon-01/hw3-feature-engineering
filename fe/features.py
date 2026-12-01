"""파생변수 생성 (3-4)

각 행의 값만 쓰기 때문에 train/test 분할 전에 만들어도 정보가 섞이지 않음
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NUM_DERIVED = ["FamilySize", "IsAlone", "FarePerPerson", "HasCabin", "LogFare"]
CAT_DERIVED = ["Title"]

# 호칭 그룹 (데이터 보고 정하지 않고 고정)
_COMMON_TITLES = {"Mr", "Mrs", "Miss", "Master"}
_TITLE_ALIASES = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}


def extract_title(name: pd.Series) -> pd.Series:
    """이름에서 호칭 추출 ('Braund, Mr. Owen Harris' -> 'Mr'), 그 외 호칭은 Rare"""
    title = name.str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    title = title.replace(_TITLE_ALIASES)
    return title.where(title.isin(_COMMON_TITLES), "Rare")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """파생변수 6개 추가

    FamilySize = SibSp + Parch + 1, IsAlone = (FamilySize == 1)
    FarePerPerson = Fare / FamilySize, HasCabin = Cabin 기록 여부
    LogFare = log(Fare + 1), Title = 이름의 호칭
    """
    out = df.copy()
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
    out["IsAlone"] = (out["FamilySize"] == 1).astype(int)
    out["FarePerPerson"] = out["Fare"] / out["FamilySize"]
    out["HasCabin"] = out["Cabin"].notna().astype(int)
    out["LogFare"] = np.log1p(out["Fare"])
    out["Title"] = extract_title(out["Name"])
    return out
