# AI4I 재평가 v1 재현 안내

## 어떤 결과를 검증할지 선택하기

현재 대시보드의 저장 모델을 확인하려면 프로젝트 루트에서 [README의 테스트](../README.md#로컬-실행)를 실행한다. 이 경로는 학습하지 않는다. 모델과 메타데이터의 해시, Test 예측 2,000건, 분류 경계, SHAP, 비용 계산 및 Streamlit 위젯을 검사한다. 검토용 [Notebook](../experiments/reevaluation_v1/evaluation.ipynb)은 실험 폴더에서 저장된 결과를 읽는다.

전체 학습을 재현하려면 아래 절차로 별도 사본을 만든다. 현재 앱 루트에서 원래 실험 스크립트를 실행하지 않는다. [preflight.json](../experiments/reevaluation_v1/preflight.json)은 초기 프로젝트의 파일 13개를 기록했다. 이후 수정된 app.py, README.md, requirements.txt와 docs 아래 새 파일은 당시 목록과 다르다.

## 초기 커밋으로 별도 사본 준비

기준은 [454003d5fd16c8764e5b26037c3de8c684e90a32](https://github.com/rkdwltn1211/AI4I-Predictive-Maintenance/tree/454003d5fd16c8764e5b26037c3de8c684e90a32)이다. RF 자료가 있는 루트에서 PowerShell로 실행한다. 새 경로만 사용하며 현재 브랜치와 기존 결과를 변경하지 않는다.

```powershell
$source = (Get-Location).Path
$base = "454003d5fd16c8764e5b26037c3de8c684e90a32"
$copy = Join-Path (Split-Path $source) "AI4I-reproduction-v1"
if (Test-Path -LiteralPath $copy) { throw "새 작업 폴더를 지정하세요." }
git clone --no-checkout -c core.autocrlf=false $source $copy
if ($LASTEXITCODE) { throw "Clone 실패" }
git -C $copy checkout --detach $base
if ($LASTEXITCODE) { throw "기준 커밋이 포함된 전체 이력이 필요합니다." }

$run = Join-Path $copy "experiments/reevaluation_v1"
New-Item -ItemType Directory -Path $run -Force | Out-Null
$inputs = @("preflight.py","preflight.json","prepare_split.py","candidates.py",
            "config.json","requirements-lock.txt","run_experiment.py","finish.py","make_review.py")
foreach ($name in $inputs) {
    Copy-Item -LiteralPath (Join-Path $source "experiments/reevaluation_v1/$name") -Destination $run -ErrorAction Stop
}
Set-Location $run
python -B preflight.py
if ($LASTEXITCODE) { throw "원본 파일 해시와 줄바꿈을 확인하세요." }
```

검사에서 원본 13개, 정상 9,661건, 고장 339건, 고유 입력 및 UDI 각 10,000개를 확인한다. 원본 CSV는 CRLF다. 불일치 시 해시 기록을 다시 만들지 말고 기준 커밋 및 바이트 변환 여부를 확인한다. 재현 사본에는 신규 docs, 기존 results, models, splits 또는 가상환경을 복사하지 않는다.

## 선택 사항 — 학습부터 다시 수행

이 단계는 1,200회 탐색 학습과 최종 모델 학습을 수행한다. 위에서 만든 사본 안에서만 실행한다. 기준 환경은 Windows 11, Python 3.12.14, 6개 병렬 작업과 모델당 1스레드다. Python Launcher가 없으면 첫 명령을 해당 Python 3.12 실행 파일로 시작한다.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-lock.txt
if ($LASTEXITCODE) { throw "설치 실패" }
& $python -m pip check
if ($LASTEXITCODE) { throw "패키지 의존성을 확인하세요." }
foreach ($step in @("prepare_split.py","run_experiment.py","make_review.py")) {
    & $python -B $step
    if ($LASTEXITCODE) { throw "$step 실행 실패" }
}
```

앱의 requirements.txt 대신 실험용 잠금 파일을 사용한다. run_experiment.py는 실행 환경의 패키지 목록을 사본의 잠금 파일에 다시 기록한다. 기존 config.json을 그대로 읽으며 후보를 다시 생성할 필요가 없다. 입력 데이터 해시와 분할표가 먼저 일치해야 한다.

## 비교 기준과 한계

- Seed 2026으로 계층화 Train 6,000 / Validation 2,000 / Test 2,000건을 고정했다. Train 내부 5-Fold 평균 AP로 4개 모델과 3가지 피처 구성에서 RF-B 후보 12를 선택했다. 탐색 AP 0.899685는 최종 Test AP와 구분한다.
- Train으로 학습하고 Validation에서 F2 최대 임계값 0.23884007031558036을 선택했다. 점수가 기준과 같아도 양성이다. Test에서 TN 1,926, FP 6, FN 7, TP 61, AP 0.950460을 기록했다.
- 원본과 사본의 splits/split_assignments.csv, results/test_predictions.csv를 UDI별로 대조한다. 패키지·OS 차이로 부동소수점 차이가 날 수 있으므로 점수 최대 절대 차이와 판정 불일치 건수를 함께 기록한다. 직렬화 파일 해시만으로 재학습 결과를 판단하지 않는다.
- 합성 고장 생성 규칙을 참고한 파생변수와 과거 전체 데이터 탐색 이력이 있다. 단일 무작위 분할의 내부 평가이며 실제 설비의 사전 경보 시간, 일반화 성능 및 비용 절감 실적을 검증하지 않았다. Test 결과에 맞추어 설정을 변경하지 않는다.

[실험 계획](../experiments/reevaluation_v1/EXPERIMENT_PLAN.md) · [당시 평가 보고서](../experiments/reevaluation_v1/reports/evaluation_report.md)
