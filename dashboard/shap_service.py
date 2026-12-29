import numpy as np
import pandas as pd
import shap

from .features import DERIVED
from .model_service import RESULTS, SPLITS


def label(column):
    name = column.split("__")[-1]
    kind = "파생" if name in DERIVED else "등급" if column.startswith("cat__") else "원본"
    return f"{name} · {kind}"


def global_values(pipe, x):
    splits = pd.read_csv(SPLITS, index_col="UDI")
    ids = splits.index[splits.split == "test"]
    z = pipe[0].transform(x.loc[ids])
    values = pd.read_csv(RESULTS / "shap_values.csv", index_col="UDI", float_precision="round_trip")
    importance = pd.read_csv(RESULTS / "shap_importance.csv", index_col=0)["mean_abs"]
    if (len(ids) != 2000 or not values.index.equals(z.index) or not values.columns.equals(z.columns)
            or not np.allclose(values.abs().mean(), importance.loc[z.columns], atol=1e-12)):
        raise ValueError("SHAP 자료와 평가 입력의 행 또는 열이 다릅니다.")
    return z, values, importance


def explain(explainer, pipe, sample, score):
    z = pipe[0].transform(sample)
    raw = explainer.shap_values(z)
    positive = raw[1] if isinstance(raw, list) else raw[:, :, 1]
    base = float(explainer.expected_value[1])
    contributions = pd.Series(positive[0], index=z.columns)
    if not np.isclose(base + contributions.sum(), score, atol=1e-8, rtol=0):
        raise ValueError("기여도 합과 모델 점수가 달라 설명을 표시할 수 없습니다.")
    return base, contributions
