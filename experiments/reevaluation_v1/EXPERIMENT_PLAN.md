# AI4I 내부 재평가 v1 사전 확정 기준

- 원본 CSV SHA-256 DC6630CD9B1F0F853922FAD78A1B6436570D3F1EC863F1DD5C4340AC56BC8A8E
- Seed 2026 고정. 원본 행 순서에서 Machine failure 계층화, sklearn train_test_split으로 Test 20% 분리 후 잔여 25% Validation. Train 60% 내부에서만 StratifiedKFold(5, shuffle=True). UDI와 등급 포함 원본 6개 값의 교집합이 있으면 중단.
- A 원본 6개, B 원본 + 공정온도−공기온도, 토크×rpm×2π/60, 토크×마모, C 등급·마모·파생 3개. 고장 유형과 ID 제외. 등급 원핫, LR 수치 표준화. 학습 Fold에서 전처리 및 클래스 가중치 결정.
- LR, RF, XGBoost, LightGBM 각 20개 후보(기본 설정 포함)를 피처군별로 공유. 정확한 후보와 분할표를 첫 fit 전에 저장. 6개 병렬 작업, 모델당 1스레드.
- 12개 구성 중 Train CV 평균 AP 최대, 동점이면 AP 표본 표준편차 최소, 입력 수 최소, LR/RF/XGB/LGBM 순. 탐색 점수는 내부 비교용. 동일 후보의 B−A도 별도 비교.
- 선정 설정을 Train만으로 다시 학습. Validation 고유 점수 이상을 양성으로 판정해 F2 최대, 동점이면 Recall, Precision, 임계값 내림차순. 기본 0.50, 기존 0.70, 최대 F1, Recall 80% 제약은 참고용. 재학습 없이 설정 고정 후 Test 한 번 평가. 저장 전후 점수 검증.
- Accuracy, Precision, Recall, F1, F2, ROC-AUC, AP, 사다리꼴 PR-AUC, 혼동행렬, FPR/FNR, Wilson 95% 구간. 점수는 미보정. 평가 후 SHAP 설명. 비용은 500대 월 3.4%, 고장 1300만원, 점검 50만원, Test Recall/FPR 및 반올림 건수, 예방 성공률 50/75/100% 가정.
- 과거 전 데이터 분석 및 합성 규칙 참조 이력이 있는 내부 재분할. 외부·시간순·현장 검증으로 해석하지 않음. 결과에 따른 분할·선정 규칙 변경 금지.
