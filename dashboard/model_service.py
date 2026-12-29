import hashlib
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import InconsistentVersionWarning

from .features import FEATURES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/ai4i2020.csv"
BASE = ROOT / "experiments/reevaluation_v1"
MODEL = BASE / "models/final_pipeline.joblib"
META = BASE / "models/model_metadata.json"
RESULTS = BASE / "results"
METRICS = RESULTS / "final_test_metrics.json"
SPLITS = BASE / "splits/split_assignments.csv"
ARTIFACTS = [DATA, MODEL, META, METRICS, SPLITS, RESULTS / "shap_values.csv",
             RESULTS / "shap_importance.csv", BASE / "preflight.json"]


def fingerprint():
    return tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in ARTIFACTS)


def load_model():
    meta = json.loads(META.read_text(encoding="utf8"))
    metrics = json.loads(METRICS.read_text(encoding="utf8"))
    expected = json.loads((BASE / "preflight.json").read_text(encoding="utf8"))["files"]
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != expected["data/ai4i2020.csv"]:
        raise ValueError("평가 데이터와 CSV가 일치하지 않습니다.")
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("저장 모델의 해시가 다릅니다.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        pipe = joblib.load(MODEL)
    if (list(pipe.feature_names_in_) != FEATURES or meta["features"] != FEATURES
            or list(pipe.classes_) != [0, 1] or pipe[-1].get_params() != meta["params"]
            or meta["threshold"] != metrics["t"]):
        raise ValueError("모델 입력, 설정 또는 임계값이 평가 기록과 다릅니다.")
    return pipe, meta["threshold"], metrics


def predict(pipe, x, threshold):
    scores = pipe.predict_proba(x[FEATURES])[:, 1]
    if not np.isfinite(scores).all():
        raise ValueError("모델 점수가 유효하지 않습니다.")
    return scores, classify(scores, threshold)


def classify(scores, threshold):
    return scores >= threshold
