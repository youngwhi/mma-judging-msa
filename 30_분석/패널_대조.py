"""
패널_대조.py — 옛 패널(ufc.stats .rda 기반) vs 새 패널(scrape 변환본 기반) 대조 (§18-2)

무엇을 보는가
    키 = (decision_id, judge_id, round). 심판 점수는 같은 mmadecisions 원본이므로 항상 같아야 하고,
    객관 지표는 같은 ufcstats.com 원본이므로 거의 같아야 한다. 다르면 (a) 매칭이 달라졌거나
    (b) 사이트 정정이 반영된 것이다. 어느 쪽인지 목록으로 남긴다.

사용법
    python 30_분석/패널_대조.py --old 30_분석/출력/panel_judge_round.csv \
        --new 30_분석/출력_신패널/panel_judge_round.csv --report 10_일자별/2026-10-02/패널_대조.md
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

KEY = ["decision_id", "judge_id", "round"]
METRICS = ["knockdowns", "significant_strikes_landed", "significant_strikes_attempted",
           "total_strikes_landed", "total_strikes_attempted", "takedown_successful",
           "takedown_attempted", "submission_attempt", "reversals", "head_landed",
           "body_landed", "leg_landed", "distance_landed", "clinch_landed", "ground_landed"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    o = pd.read_csv(a.old)
    n = pd.read_csv(a.new)
    o["date"] = pd.to_datetime(o["date"]); n["date"] = pd.to_datetime(n["date"])
    L: list[str] = []
    out = L.append

    out("# 옛 패널 vs 새 패널 대조 (§18-2)")
    out("")
    out(f"생성: `30_분석/패널_대조.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음.")
    out(f"옛: `{a.old}` / 새: `{a.new}`")
    out("")
    out("## 1. 크기")
    out("")
    out("| | 옛 | 새 |")
    out("|---|---:|---:|")
    out(f"| 심판×라운드 행 | {len(o):,} | {len(n):,} |")
    out(f"| 경기 | {o.decision_id.nunique():,} | {n.decision_id.nunique():,} |")
    out(f"| 라운드 | {o.drop_duplicates(['decision_id','round']).shape[0]:,} | {n.drop_duplicates(['decision_id','round']).shape[0]:,} |")
    out(f"| 심판 | {o.judge_id.nunique():,} | {n.judge_id.nunique():,} |")
    out(f"| 날짜 범위 | {o.date.min():%Y-%m-%d} ~ {o.date.max():%Y-%m-%d} | {n.date.min():%Y-%m-%d} ~ {n.date.max():%Y-%m-%d} |")
    out("")

    m = o.merge(n, on=KEY, how="outer", suffixes=("_o", "_n"), indicator=True)
    only_o = m[m._merge == "left_only"]; only_n = m[m._merge == "right_only"]; both = m[m._merge == "both"]
    out("## 2. 행 집합")
    out("")
    out(f"- 양쪽 다 있음: **{len(both):,}**")
    out(f"- 옛에만 있음: **{len(only_o):,}** (경기 {only_o.decision_id.nunique()})")
    out(f"- 새에만 있음: **{len(only_n):,}** (경기 {only_n.decision_id.nunique()})")
    out("")
    if len(only_n):
        cut = only_n.date_n > o.date.max()
        out(f"새에만 있는 행 중 옛 커버리지(~{o.date.max():%Y-%m-%d}) 이후: {int(cut.sum()):,} 행 / 경기 {only_n[cut].decision_id.nunique()} — 기간 연장분. 커버리지 안에서 새로 붙은 경기: {only_n[~cut].decision_id.nunique()}")
        ex = only_n[~cut].drop_duplicates("decision_id")[["decision_id", "date_n", "winner_n", "loser_n"]].head(10)
        if len(ex):
            out("")
            out("| decision_id | 날짜 | 승자 | 패자 |")
            out("|---|---|---|---|")
            for r in ex.itertuples():
                out(f"| {r.decision_id} | {r.date_n:%Y-%m-%d} | {r.winner_n} | {r.loser_n} |")
        out("")
    if len(only_o):
        out("옛에만 있는 경기 (새 소스에서 빠진 것 — `Overturned` 재분류 또는 매칭 실패):")
        out("")
        out("| decision_id | 날짜 | 승자 | 패자 |")
        out("|---|---|---|---|")
        for r in only_o.drop_duplicates("decision_id")[["decision_id", "date_o", "winner_o", "loser_o"]].head(20).itertuples():
            out(f"| {r.decision_id} | {r.date_o:%Y-%m-%d} | {r.winner_o} | {r.loser_o} |")
        out("")

    out("## 3. 양쪽 다 있는 행의 일치율")
    out("")
    out("| 항목 | 일치율 | 불일치 행 |")
    out("|---|---:|---:|")
    def agree(col):
        eq = (both[col + "_o"].fillna(-9) == both[col + "_n"].fillna(-9))
        return eq.mean(), int((~eq).sum())
    for c in ["score_a", "score_b", "fighter_a", "fighter_b", "ufc_id"]:
        r, k = agree(c)
        out(f"| {c} | {r*100:.2f}% | {k:,} |")
    for c in METRICS:
        for side in ("_a", "_b"):
            r, k = agree(c + side)
            out(f"| {c}{side} | {r*100:.2f}% | {k:,} |")
    out("")
    out("`ufc_id` 는 옛 정수 id, 새 URL 해시이므로 일치율 0% 가 정상이다. `fighter_a/b` 와 심판 점수는 같은 mmadecisions 원본이므로 100% 여야 한다.")
    out("")
    # 지표 불일치 경기 목록
    dis = pd.Series(False, index=both.index)
    for c in METRICS:
        for side in ("_a", "_b"):
            dis |= (both[c + side + "_o"].fillna(-9) != both[c + side + "_n"].fillna(-9))
    d = both[dis]
    out(f"객관 지표가 하나라도 다른 행: **{len(d):,}** (경기 {d.decision_id.nunique()}, 라운드 {d.drop_duplicates(['decision_id','round']).shape[0]})")
    out("")
    if len(d):
        out("| decision_id | 날짜 | 경기 | 라운드 | 유효타_a 옛→새 | 유효타_b 옛→새 |")
        out("|---|---|---|---:|---|---|")
        for r in d.drop_duplicates(["decision_id", "round"]).head(25).itertuples():
            out(f"| {r.decision_id} | {r.date_o:%Y-%m-%d} | {r.winner_o} vs {r.loser_o} | {r.round} | "
                f"{r.significant_strikes_landed_a_o:g}→{r.significant_strikes_landed_a_n:g} | "
                f"{r.significant_strikes_landed_b_o:g}→{r.significant_strikes_landed_b_n:g} |")
        out("")
    out("규칙(§18-5 항목 8): 두 소스 모두 ufcstats.com 이므로 차이는 스크랩 시점의 정정 반영 여부다. **최신 스크랩(새 패널)을 믿되 이 목록을 남긴다.** 어느 쪽이 맞는지는 판단하지 않는다.")
    out("")
    out("## 4. 새 패널에만 있는 열")
    out("")
    extra = sorted(set(n.columns) - set(o.columns))
    out(f"- {', '.join(f'`{c}`' for c in extra)}")
    if "control_time_a" in n.columns:
        ct = n[["control_time_a", "control_time_b"]]
        out(f"- `control_time` 결측 행: {int(ct.isna().any(axis=1).sum())} / {len(n):,}; 범위 {ct.min().min():g}~{ct.max().max():g}초; 양쪽 합 > 300초인 라운드: {int(((ct.control_time_a + ct.control_time_b) > 300).sum())}")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:40]))
    print(f"... 보고서: {a.report}")


if __name__ == "__main__":
    main()
