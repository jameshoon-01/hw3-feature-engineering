"""테스트용 가짜 데이터 (Titanic과 컬럼 형식만 같고 값은 랜덤)"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_fake_titanic(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pclass = rng.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
    sex = rng.choice(["male", "female"], n, p=[0.65, 0.35])
    age = np.clip(rng.normal(30, 14, n), 0.42, 80).round(1)
    sibsp = rng.poisson(0.5, n)
    parch = rng.poisson(0.4, n)
    fare = np.exp(rng.normal(4.2 - 0.6 * pclass, 0.6, n)).round(4)
    embarked = rng.choice(["S", "C", "Q"], n, p=[0.72, 0.19, 0.09])

    # '성, 호칭. 이름' 형식, 드문 호칭도 포함
    title = np.where(sex == "male", np.where(age < 13, "Master", "Mr"),
                     np.where(rng.random(n) < 0.4, "Mrs", "Miss")).astype(object)
    rare_rows = rng.choice(n, max(3, n // 35), replace=False)
    title[rare_rows] = rng.choice(["Dr", "Rev", "Col", "Mlle", "Ms", "Mme", "the Countess"], len(rare_rows))
    name = [f"Family{i}, {t}. Given{i}" for i, t in enumerate(title)]

    # 객실 번호는 주로 1등석만
    has_cabin = rng.random(n) < np.where(pclass == 1, 0.8, 0.05)
    cabin = [f"{rng.choice(list('ABCDE'))}{rng.integers(1, 120)}" if h else None for h in has_cabin]

    logit = 2.4 * (sex == "female") - 0.9 * (pclass - 2) - 0.03 * (age - 30) - 1.0
    survived = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    df = pd.DataFrame({
        "PassengerId": np.arange(1, n + 1),
        "Survived": survived,
        "Pclass": pclass,
        "Name": name,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Ticket": [str(rng.integers(100000, 999999)) for _ in range(n)],
        "Fare": fare,
        "Cabin": cabin,
        "Embarked": embarked,
    })
    df.loc[rng.choice(n, round(n * 0.2), replace=False), "Age"] = np.nan
    df.loc[rng.choice(n, 2, replace=False), "Embarked"] = np.nan
    return df
