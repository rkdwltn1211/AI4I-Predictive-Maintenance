import numpy as np
import pandas as pd

RAW = {"Type": "Type", "Air temperature [K]": "Air",
       "Process temperature [K]": "Process", "Rotational speed [rpm]": "RPM",
       "Torque [Nm]": "Torque", "Tool wear [min]": "Wear"}
DERIVED = ["Temp_diff", "Power", "Torque_Wear"]
FEATURES = [*RAW.values(), *DERIVED]
LIMIT = {"L": 11000, "M": 12000, "H": 13000}


def build_features(raw):
    x = raw.loc[:, list(RAW.values())].copy()
    if not x.Type.isin(LIMIT).all():
        raise ValueError("제품 등급은 L, M, H 중 하나여야 합니다.")
    numeric = x.columns[1:]
    x[numeric] = x[numeric].apply(pd.to_numeric, errors="raise")
    if (not np.isfinite(x[numeric]).all().all() or (x[numeric] < 0).any().any()
            or (x[["Air", "Process", "RPM"]] == 0).any().any()):
        raise ValueError("센서 입력 범위와 누락값을 확인하세요.")
    x["Temp_diff"] = x.Process - x.Air
    x["Power"] = x.Torque * x.RPM * (2 * np.pi / 60)
    x["Torque_Wear"] = x.Torque * x.Wear
    if not np.isfinite(x[DERIVED]).all().all():
        raise ValueError("파생변수 계산 범위를 벗어났습니다.")
    return x


def signals(row):
    return {
        "HDF": row.Temp_diff < 8.6 and row.RPM < 1380,
        "PWF": row.Power < 3500 or row.Power > 9000,
        "OSF": row.Torque_Wear > LIMIT[row.Type],
        "마모 200분 이상 (참고)": row.Wear >= 200,
    }
