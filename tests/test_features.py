"""파생변수 테스트"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from fe.features import CAT_DERIVED, NUM_DERIVED, add_features, extract_title


def test_title_extraction():
    names = pd.Series([
        "Kim, Mr. Jihoon",
        "Lee, Mrs. Sora (Mina Park)",
        "Park, Miss. Yuna",
        "Choi, Master. Minho",
        "Jung, Mlle. Ara",                  # Mlle -> Miss
        "Han, Ms. Bora",                    # Ms -> Miss
        "Seo, Mme. Dain",                   # Mme -> Mrs
        "Yoon, Dr. Taeho",                  # 드문 호칭 -> Rare
        "Shin, the Countess. of (Eun Bi)",  # 호칭이 두 단어 -> Rare
        "NoTitleHere",                      # 형식이 다름 -> Rare
    ])
    expected = ["Mr", "Mrs", "Miss", "Master", "Miss", "Miss", "Mrs", "Rare", "Rare", "Rare"]
    assert extract_title(names).tolist() == expected


def test_add_features_values():
    df = pd.DataFrame({
        "Name": ["Kim, Mr. Jihoon", "Lee, Mrs. Sora"],
        "SibSp": [0, 1],
        "Parch": [0, 2],
        "Fare": [8.0, 40.0],
        "Cabin": [None, "C85"],
    })
    out = add_features(df)
    assert out["FamilySize"].tolist() == [1, 4]
    assert out["IsAlone"].tolist() == [1, 0]
    assert out["FarePerPerson"].tolist() == [8.0, 10.0]
    assert out["HasCabin"].tolist() == [0, 1]
    assert out["Title"].tolist() == ["Mr", "Mrs"]
    assert np.allclose(out["LogFare"], np.log([9.0, 41.0]))  # log(Fare + 1)


def test_log_fare_handles_zero_fare():
    df = pd.DataFrame({"Name": ["Kim, Mr. Jihoon"], "SibSp": [0], "Parch": [0], "Fare": [0.0], "Cabin": [None]})
    assert add_features(df)["LogFare"].tolist() == [0.0]


def test_add_features_does_not_modify_input():
    df = pd.DataFrame({"Name": ["Kim, Mr. Jihoon"], "SibSp": [0], "Parch": [0], "Fare": [8.0], "Cabin": [None]})
    before = df.copy()
    out = add_features(df)
    pd.testing.assert_frame_equal(df, before)
    assert set(NUM_DERIVED + CAT_DERIVED) <= set(out.columns)


if __name__ == "__main__":
    for name, func in list(globals().items()):
        if name.startswith("test_"):
            func()
            print("통과:", name)
