# 과제3: 특성 공학(Feature Engineering) 파이프라인 구현 및 성능 비교 실험

Kaggle Titanic 데이터로 결측 처리, 인코딩, 스케일링, 파생변수, 변수 선택 방법을 바꿔 가며 모델 성능을 비교했습니다.

실행 결과는 [`hw3_feature_engineering.ipynb`](hw3_feature_engineering.ipynb)에서 볼 수 있습니다.

## 폴더 구조

```
hw3_feature_engineering.ipynb   전체 실행 노트북
fe/                             실험 코드
  data.py                       데이터 로드, 분할
  features.py                   파생변수
  pipeline.py                   전처리 설정 -> sklearn Pipeline
  experiments.py                실험 목록, 교차검증
  eda.py                        EDA 표, 그래프
  analysis.py                   결과 비교, 보고서용 표와 그래프
  final.py                      GridSearchCV, test 평가, 변수 중요도, SHAP
  plots.py                      그래프 스타일
run_eda.py, run_experiments.py, run_final.py, run_automl.py   단계별 실행 스크립트
tests/                          테스트 (가짜 데이터)
data/                           train.csv 넣는 곳 (저장소에는 없음)
results/, figures/              결과 표, 그래프
```

## 실행 방법

1. 환경 설치 (Python 3.13에서 실행)

   ```
   conda create -n hw3 python=3.13 -y
   conda activate hw3
   pip install -r requirements.txt
   pip install -r requirements-extra.txt   # SHAP, AutoML, pytest
   ```

2. [Kaggle Titanic](https://www.kaggle.com/competitions/titanic/data)에서 `train.csv`를 받아 `data/`에 넣기
   (대회 규칙상 데이터는 저장소에 올리지 않았습니다)

3. 노트북 실행

   ```
   jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 hw3_feature_engineering.ipynb
   ```

   스크립트로 단계별 실행도 가능합니다. 병렬 실행에서 문제가 생기면 `--n-jobs 1`을 붙이면 됩니다.

   ```
   python run_eda.py
   python run_experiments.py
   python run_final.py
   python run_automl.py
   python -m pytest -q
   ```

## 실험 내용

- 모델: Logistic Regression, Random Forest
- 평가: train/test 8:2 층화 분할, train에서 층화 5-fold 교차검증 5회 반복, 주 지표 ROC-AUC
- 필수 비교 (Base, Exp-1~3)

  | 실험 | 결측 처리 | 인코딩 | 스케일링 | Feature Selection |
  |---|---|---|---|---|
  | Base | 없음 | 없음 | 없음 | X |
  | Exp-1 | Mean | One-Hot | Standard | X |
  | Exp-2 | Median | Label | MinMax | O |
  | Exp-3 | Most Frequent | One-Hot | Robust | O |

- 요소별 비교: 기준 구성(Median, One-Hot, Standard, 파생변수 포함)에서 결측 처리(A), 인코딩(B), 스케일링(C), 파생변수(D), 변수 선택(E)을 하나씩 바꿔서 비교
- 파생변수: FamilySize, IsAlone, FarePerPerson, HasCabin, LogFare, Title
- 변수 선택: 상관계수 0.8 이상인 특성 쌍 제거 + Random Forest 중요도 상위 N개
- 추가: GridSearchCV, 순열 중요도, SHAP, FLAML AutoML
- 랜덤 시드는 42로 고정 (`fe/data.py`)
