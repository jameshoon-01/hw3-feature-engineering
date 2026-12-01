"""eda 테스트"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from fake_data import make_fake_titanic

from fe import eda


def test_chi_square_reproduces_lecture_example():
    """강의 예제 (성별 x 생존, 889명)의 카이제곱 260.75 재현"""
    table = pd.DataFrame([[81, 231], [468, 109]], index=["female", "male"], columns=[0, 1])
    result = eda.chi_square_test(table)
    assert abs(result["chi2"] - 260.75) < 0.01
    assert result["dof"] == 1 and result["n"] == 889
    assert result["p_value"] < 0.05


def test_chi_square_table_covers_categorical_variables():
    df = make_fake_titanic(300, seed=3)
    table = eda.chi_square_table(df)
    assert set(table["variable"]) == set(eda.CHI_SQUARE)
    embarked = table.set_index("variable").loc["Embarked"]
    assert embarked["n"] == df["Embarked"].notna().sum()  # 결측 행은 제외
    assert table["cramers_v"].between(0, 1).all()


def test_numeric_summary_has_shape_statistics():
    df = make_fake_titanic(300, seed=3)
    summary = eda.numeric_summary(df).set_index("column")
    assert {"skew", "kurtosis", "n_outliers"} <= set(summary.columns)
    fare = df["Fare"].dropna()
    q1, q3 = fare.quantile([0.25, 0.75])
    expected = ((fare < q1 - 1.5 * (q3 - q1)) | (fare > q3 + 1.5 * (q3 - q1))).sum()
    assert summary.loc["Fare", "n_outliers"] == expected
    assert np.isclose(summary.loc["Fare", "kurtosis"], fare.kurt())


if __name__ == "__main__":
    for name, func in list(globals().items()):
        if name.startswith("test_"):
            func()
            print("통과:", name)
