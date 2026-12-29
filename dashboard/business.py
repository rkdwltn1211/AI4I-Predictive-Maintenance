from math import isfinite


def simulate(n, rate, repair, downtime, inspect, recall, fpr, success):
    if not all(0 <= p <= 1 for p in (rate, recall, fpr, success)):
        raise ValueError("비율은 0~1 범위여야 합니다.")
    if not all(isfinite(x) and x >= 0 for x in (n, repair, downtime, inspect)):
        raise ValueError("대수와 비용은 유한한 음이 아닌 값이어야 합니다.")
    failures = round(n * rate)
    detected = round(failures * recall)
    missed = failures - detected
    false = round((n - failures) * fpr)
    loss = repair + downtime
    before = failures * loss
    parts = {"탐지 점검": detected * inspect, "미탐 손실": missed * loss,
             "오탐 점검": false * inspect, "예방 실패 손실": detected * (1 - success) * loss}
    after = sum(parts.values())
    saved = before - after
    return dict(before=before, after=after, saved=saved, annual=saved * 12,
                ratio=saved / before if before else None, parts=parts,
                failures=failures, detected=detected, missed=missed, false=false)
