#!/usr/bin/env python3
"""
추가검증_표본가늠.py — 2026-09-05 이후 새 경기로 한 번 더 시험하면 얼마나 근거가 되나 (표본 크기 가늠)

무엇을: 이미 연 홀드아웃(2024-01 ~ 2026-09-05)의 예측값에서 '이벤트 k개'를 반복해 뽑아, 그 크기의 새 시험에서
       부스팅 − 단일 지표(예산 20%) 차이가 얼마나 흔들리는지 본다. 참 효과가 홀드아웃 추정치와 같다고 가정했을 때
       '차이 > 0 이 95% 수준에서 확인될' 비율(검정력 근사)도 낸다. 새 자료는 쓰지 않는다(없다).

    python 30_분석/추가검증_표본가늠.py --report 10_일자별/2026-11-29/추가검증_표본가늠.md
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from Phase3_사다리 import capture  # noqa: E402

SEED = 20261129
DRAWS = 4000
B = 0.20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, default=HERE / "출력" / "phase3_holdout_pred.csv")
    ap.add_argument("--panel", type=Path, default=HERE / "출력" / "panel_judge_round.csv")
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.pred, index_col=0)
    y = d.y_split.values.astype(int); ev = d.event_id.values
    s1, s3 = d["1 단일 지표"].values, d["3 부스팅"].values
    uniq = np.unique(ev); ev_idx = {e: np.where(ev == e)[0] for e in uniq}
    full = capture(y, s3, B) - capture(y, s1, B)
    # 최근 1년의 월별 이벤트·라운드 수 (패널 기준)
    p = pd.read_csv(a.panel, usecols=["decision_id", "round", "date"]); p["date"] = pd.to_datetime(p.date)
    r = p.drop_duplicates(["decision_id", "round"]); last = r.date.max()
    y26 = d[d.year == 2026]; months26 = (last - pd.Timestamp("2026-01-01")).days / 30.44
    ev_pm, rd_pm = y26.event_id.nunique() / months26, len(y26) / months26
    gap_m = (pd.Timestamp(datetime.now().date()) - last).days / 30.44
    k_now = int(round(ev_pm * gap_m))

    rng = np.random.default_rng(SEED)
    rows = []
    for k in sorted({k_now, 10, 20, 40, 80, len(uniq)}):
        diffs, ns = [], []
        for _ in range(DRAWS):
            idx = np.concatenate([ev_idx[e] for e in rng.choice(uniq, size=k, replace=True)])
            if y[idx].sum() == 0:
                continue
            diffs.append(capture(y[idx], s3[idx], B) - capture(y[idx], s1[idx], B)); ns.append(len(idx))
        diffs = np.array(diffs); sd = diffs.std(ddof=1)
        rows.append(dict(k=k, rounds=np.mean(ns), sd=sd, lo=np.percentile(diffs, 2.5), hi=np.percentile(diffs, 97.5),
                         neg=(diffs <= 0).mean(), power=(diffs > 1.96 * sd).mean()))
    L = []; o = L.append
    o("# 추가 검증의 표본 가늠 — 2026-09-05 이후 경기로 한 번 더 시험하면 (추가 탐색)")
    o(""); o(f"생성: `30_분석/추가검증_표본가늠.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 시드 {SEED}, 이벤트 재표집 {DRAWS:,}회. 새 자료는 쓰지 않았다(홀드아웃 예측값에서 같은 크기를 뽑아 본 것).")
    o(""); o("## 0. 사실")
    o(""); o(f"- 현재 자료의 마지막 경기일: **{last:%Y-%m-%d}** (심판 점수 수집 종료 시점). 홀드아웃은 2024-01 ~ {last:%Y-%m-%d}, {len(d):,}라운드·이벤트 {len(uniq)}개. 연도별 라운드 {d.year.value_counts().sort_index().to_dict()}.")
    o(f"- 2026년 속도: 월 {ev_pm:.1f}개 이벤트, 월 {rd_pm:.0f}라운드(판정까지 간 경기의 3인 완비 라운드). 마지막 경기일부터 오늘까지 {gap_m:.1f}개월 → 새로 생겼을 분량은 **이벤트 약 {k_now}개, 라운드 약 {rd_pm*gap_m:.0f}개, 갈린 라운드 약 {rd_pm*gap_m*y.mean():.0f}개** (홀드아웃 갈림 비율 {100*y.mean():.1f}% 적용).")
    o(f"- 홀드아웃 전체에서 부스팅 − 단일 지표(예산 20%) = {100*full:+.1f}%p.")
    o(""); o("## 1. 시험 크기별 흔들림")
    o(""); o("| 새 시험의 이벤트 수 | 평균 라운드 | 차이의 표준편차 (%p) | 차이가 놓일 95% 범위 (%p) | 차이가 0 이하로 나올 비율 | 확인될 비율 (검정력 근사) |"); o("|---:|---:|---:|---|---:|---:|")
    for r_ in rows:
        tag = " ← 지금 구할 수 있는 분량" if r_["k"] == k_now else (" (홀드아웃 전체 크기)" if r_["k"] == len(uniq) else "")
        o(f"| {r_['k']}{tag} | {r_['rounds']:.0f} | {100*r_['sd']:.1f} | {100*r_['lo']:+.1f} ~ {100*r_['hi']:+.1f} | {100*r_['neg']:.0f}% | {100*r_['power']:.0f}% |")
    o(""); o("## 2. 읽는 법")
    o(""); o("- '확인될 비율'은 참 효과가 홀드아웃 추정치와 같다고 가정하고, 뽑힌 차이가 0 에서 표준편차의 1.96배 넘게 떨어진 비율이다. 가정이 낙관적이면 실제는 더 낮다.")
    o("- 같은 홀드아웃에서 다시 뽑은 것이므로 '새 시기에는 효과가 달라질 수 있다'는 불확실성은 들어 있지 않다.")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
