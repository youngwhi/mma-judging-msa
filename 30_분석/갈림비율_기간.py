"""
갈림비율_기간.py — 주 지표(라운드 갈림 비율)를 기간 평균·연도 추세·최근 5년·2024년 이후로 나눠 보고 (§23)

왜: 22.1% 는 2014~2026 의 평균이지 '현재 시스템의 값'이 아니다. 연도별로 내려오는 추세가 있으므로
    헤드라인은 기간 평균 + 추세 + 최근 구간을 함께 적는다. 체제 분할은 하지 않는다(§23).

    python 30_분석/갈림비율_기간.py --data 20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --report 10_일자별/2026-10-13/갈림비율_기간.md
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmadata as md  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    raw = md.load(a.data)
    L3 = md.subset(raw, "L1", "L2", "L3")
    g = L3.groupby("round_key")
    r = pd.DataFrame({"split": g["diff_raw"].agg(lambda s: len(set(np.sign(s).astype(int))) > 1),
                      "date": g["date"].first()})
    r["year"] = r.date.dt.year
    yt = r.groupby("year")["split"].agg(rounds="size", splits="sum")
    yt["rate"] = yt.splits / yt.rounds
    sl = stats.linregress(yt.index.values, yt.rate.values)
    last_year = int(yt.index.max())
    def seg(mask, name):
        s = r[mask]; return name, int(len(s)), int(s.split.sum()), s.split.mean()
    rows = [seg(pd.Series(True, index=r.index), f"전체 {int(yt.index.min())}~{last_year} (기간 평균)"),
            seg(r.year >= last_year - 4, f"최근 5년 {last_year - 4}~{last_year}"),
            seg(r.year >= 2024, "2024년 이후 (시간 홀드아웃 구간)"),
            seg(r.year <= 2023, "2023년 이전 (Phase 3 학습 구간)"),
            seg(r.date >= "2025-08-06", "2025-08-06 이후 (impact→damage 개정 후)")]
    L = ["# 라운드 갈림 비율 — 기간 평균, 추세, 최근 구간 (§23)", "",
         f"생성: `30_분석/갈림비율_기간.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 표본: 3인 완비 L3 {len(r):,}라운드.", "",
         "| 구간 | 라운드 | 갈린 라운드 | 갈림 비율 |", "|---|---:|---:|---:|"]
    for name, n, k, p in rows:
        L.append(f"| {name} | {n:,} | {k:,} | **{100 * p:.1f}%** |")
    L += ["", f"연도별 선형 추세: **{100 * sl.slope:+.2f}%p/년** (p = {sl.pvalue:.3f}), {int(yt.index.min())}년 {100 * yt.rate.iloc[0]:.1f}% → {last_year}년 {100 * yt.rate.iloc[-1]:.1f}%", "",
          "| 연도 | 라운드 | 갈림 비율 |", "|---|---:|---:|"]
    for y, row in yt.iterrows():
        L.append(f"| {y} | {int(row.rounds):,} | {100 * row.rate:.1f}% |")
    L += ["", "읽는 법: 헤드라인은 '기간 평균 22%대, 연 −0.4%p 추세, 최근 5년 21%대'처럼 셋을 함께 쓴다. 단일 값 하나가 현행 시스템을 대표한다고 쓰지 않는다."]
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:16]))


if __name__ == "__main__":
    main()
