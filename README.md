# 🏭 설비 고장 위험 대시보드

[**Live Demo · Random Forest 대시보드 열기**](https://ai4i-maintenance-dashboard.streamlit.app/)

[UCI AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset) 합성 데이터로 입력 시점의 고장 여부를 분류하는 Streamlit 앱입니다. Random Forest의 판정과 SHAP 기여도를 확인하고, 예방정비 가정에 따라 월 비용을 비교할 수 있습니다. 미래 고장 시점이나 잔여 수명을 예측하지 않습니다.

## RF v1 실행 화면

아래 이미지는 로컬 Streamlit 실행 화면이다. 각 이미지를 선택하면 전체 탭을 볼 수 있다. [초기 LightGBM 화면](docs/screenshots/)은 기존 경로에 보존했다.

| EDA | 고장 위험 예측 |
|---|---|
| [![EDA](docs/screenshots/rf-v1/eda.png)](docs/screenshots/rf-v1/eda.png) | [![고장 위험 점수](docs/screenshots/rf-v1/prediction.png)](docs/screenshots/rf-v1/prediction.png) |
| **SHAP 분석** | **비용 시뮬레이션** |
| [![SHAP 기여도](docs/screenshots/rf-v1/shap.png)](docs/screenshots/rf-v1/shap.png) | [![예방정비 시나리오](docs/screenshots/rf-v1/cost.png)](docs/screenshots/rf-v1/cost.png) |

예측과 SHAP 화면의 공통 입력은 다음과 같다.

| 등급 | 공기 온도 | 공정 온도 | 회전속도 | 토크 | 공구 마모 |
|---|---:|---:|---:|---:|---:|
| L | 300.0 K | 310.0 K | 2,738 rpm | 40.0 Nm | 100분 |

온도차 10.00 K, 동력 11,468.91 W, 토크×마모 4,000 Nm·min으로 두 화면의 모델 점수는 **0.94250**(점검 권고)이다. 동력이 데이터 관측 범위를 벗어나 경고가 표시된다. 입력 연동을 보여주는 가상 사례이며 미보정 점수를 실제 고장 확률로 해석할 수 없다. 비용 화면은 개별 예측과 별도로 내부 Test 지표와 예방 성공률 75% 가정을 사용한다.

[원본 커밋 기반 재현 절차 및 검증 방법](docs/REPRODUCIBILITY.md)

## 로컬 실행

Python 3.12.14와 Windows 11에서 검증했습니다. 프로젝트 루트에서 실행하세요. 기존 환경이 있으면 생성·설치는 생략합니다.

```powershell
py -3.12 -m venv .venv-dashboard
.\.venv-dashboard\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-dashboard\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Python Launcher가 없다면 첫 줄의 `py -3.12` 대신 Python 3.12 실행 파일 경로를 사용하세요. 기본 주소는 [localhost:8501](http://127.0.0.1:8501)입니다. 종료는 Ctrl+C입니다.

```powershell
.\.venv-dashboard\Scripts\python.exe -m unittest discover -s tests -v
```

테스트는 저장된 Test 예측 2,000건, 판정 경계, 입력 검증, SHAP 가산성, 비용 시나리오, Streamlit 위젯 갱신을 검사합니다. 재학습은 수행하지 않습니다.

## 화면 및 해석

- **EDA** — 10,000건 중 정상 9,661건, 고장 339건(3.39%)입니다. 회전속도 IQR 이상치 418건 중 35건(8.37%)이 고장이라 해당 관측치를 유지했습니다. 유형별 표시는 총 373건으로 중복 및 타깃 불일치가 있습니다.
- **고장 예측** — 등급, 공기·공정 온도, 회전속도, 토크, 공구 마모 시간에 온도차(공정−공기), 동력(토크×RPM×2π/60), 토크×마모를 추가합니다. 저장된 Pipeline이 등급을 원핫 인코딩해 11열을 분류합니다. 판정에는 메타데이터의 전체 정밀도 임계값 **0.23884007031558036 이상**을 사용합니다. 미보정 점수를 실제 발생 확률로 해석하지 마세요.
- **SHAP** — Test의 평균 절대 기여도, 고정 500건 표본 분포, 현재 입력의 점수 구성을 제공합니다. 회전속도, 온도차, 동력, 토크×마모 순으로 평균 절대 기여도가 높았습니다. 기여도와 규칙 기반 참고 신호는 물리적 고장 원인을 확정하지 않습니다.
- **비용 계산기** — 기본으로 Test Recall과 FPR을 사용합니다. 가상 성능 설정을 해제하면 측정값으로 돌아갑니다. 월 발생률과 예방 성공률은 사용자가 정하는 가정입니다.

## 내부 재평가 v1

Seed 2026, 계층화 Train 6,000 / Validation 2,000 / Test 2,000건입니다. 식별자와 고장 유형은 입력에서 제외했습니다. Train 내부 5-Fold에서 모델 4종 × 입력 구성 3종 × 후보 20개를 비교했습니다. 아래 값은 탐색에 사용한 평균 AP입니다.

| 모델 | 원본 6개 | 원본+파생 9개 | 기존 선택 5개 |
|---|---:|---:|---:|
| Logistic Regression | .4420 | .4764 | .4052 |
| Random Forest | .7958 | .8997 | .7829 |
| XGBoost | .7692 | .8722 | .7412 |
| LightGBM | .7893 | .8839 | .7442 |

평균 AP 최대 기준으로 RF 후보 12를 선택했습니다. 작은 점수 차이로 모델의 일반적인 우위를 판단할 수 없습니다. Validation에서 F2를 최대화한 결과 기본 0.50 대비 미탐은 15→14건, 오탐은 0→3건이었습니다.

| 최종 Test | 결과 |
|---|---:|
| TN / FP / FN / TP | 1,926 / 6 / 7 / 61 |
| Accuracy | 99.35% |
| Precision | 91.04% |
| Recall | 89.71% |
| F1 / F2 | .9037 / .8997 |
| ROC-AUC | .9893 |
| AP / 사다리꼴 PR-AUC | .9505 / .9503 |

고장 표본은 68건이며 Recall의 Wilson 95% 구간은 80.24~94.92%입니다. 전체 데이터를 과거에 탐색했고 합성 생성 규칙을 피처 설계에 활용했습니다. 시간순 검증과 실제 설비 외부 검증은 수행하지 않았습니다.

[실험 보고서](experiments/reevaluation_v1/reports/evaluation_report.md) · [최종 지표](experiments/reevaluation_v1/results/final_test_metrics.json) · [모델 설정](experiments/reevaluation_v1/models/model_metadata.json)

## 가상 월 비용

설비 500대, 월 고장률 3.4%, 건당 수리비 500만원과 중단 손실 800만원, 점검비 50만원을 가정합니다. 측정된 Recall 61/68, FPR 6/1932를 적용하고 건수를 정수로 반올림하면 고장 17건 중 탐지 15건, 미탐 2건, 별도 오탐 2건입니다.

월 기준 비용은 22,100만원이며 도입 후 예상 비용은 1,300 × (17 − 15 × 성공률) + 50 × 17만원입니다. 예방 실패 시 점검비와 고장 손실을 모두 반영합니다.

| 성공률 가정 | 월 예상 비용(만원) | 월 예상 절감액(만원) | 절감률 |
|---|---:|---:|---:|
| 50% | 13,200 | 8,900 | 40.3% |
| 75% (기본) | 8,325 | 13,775 | 62.3% |
| 100% | 3,450 | 18,650 | 84.4% |

구축비와 운영비는 제외했습니다. 월 고장률, 사전 대응 가능 시간, 예방 성공률은 현장에서 검증되지 않았습니다. 연간 값은 동일 조건을 12개월 반복한 단순 환산입니다.

## 변경 이력 및 배포 환경

1. [초기 LightGBM 프로젝트](https://github.com/rkdwltn1211/AI4I-Predictive-Maintenance/tree/454003d5fd16c8764e5b26037c3de8c684e90a32)의 Notebook 3개, `lgbm_final.pkl`, `docs/screenshots/`는 과거 기록입니다. 기존 저장 모델의 재평가 2,000건 중 1,618건은 마지막 교차검증 폴드 학습에 포함됐습니다.
2. 별도 내부 재평가에서 모델 선택, 임계값 결정, 최종 평가를 분리했습니다. 초기 결과와 데이터 분할·입력·모델이 달라 동일 조건의 성능 향상으로 비교할 수 없습니다.
3. 검증된 Random Forest 파이프라인을 Streamlit 앱에 연결했습니다. 예측과 SHAP에서 같은 입력을 공유하고, 비용 계산에는 저장된 Test 지표를 사용합니다.

4. Streamlit Community Cloud의 Python 3.12에서 네 탭과 예측·SHAP 점수, 비용 시나리오 3개를 확인했습니다.

GitHub 기본 브랜치는 `main`입니다. 대표 앱은 [`feature/rf-dashboard-v1`](https://github.com/rkdwltn1211/AI4I-Predictive-Maintenance/tree/feature/rf-dashboard-v1)의 `app.py`를 실행합니다. `main`에만 반영한 변경은 대표 앱에 자동으로 적용되지 않습니다. 배포 소스를 변경하기 전까지 이 브랜치를 유지하세요.

배포 시 `app.py`, `dashboard/`, `.streamlit/config.toml`, `requirements.txt`, `data/ai4i2020.csv`와 아래 `experiments/reevaluation_v1/` 파일 구조를 유지하세요.

- `preflight.json` (원본 CSV 해시)
- `models/final_pipeline.joblib`, `models/model_metadata.json`
- `results/final_test_metrics.json`, `results/shap_importance.csv`, `results/shap_values.csv`
- `splits/split_assignments.csv`
- 테스트에는 `results/test_predictions.csv`도 필요합니다.

신뢰할 수 있는 저장 모델만 로드하세요. 실험용 환경과 앱 환경은 분리합니다. 실험 당시의 `preflight.py`는 당시 앱·문서·의존성까지 비교하므로 변경된 루트에서는 실패합니다. 실험 재실행에는 당시 원본의 별도 복사본을 사용하세요. 검증된 결과를 덮어쓰지 마세요.
