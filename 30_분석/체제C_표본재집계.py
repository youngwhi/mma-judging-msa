#!/usr/bin/env python3
"""mmadecisions 수집분으로 체제 C 후보 구간의 실사용 표본을 집계한다.

배경 (00_기획/의사결정_기록.md §8)
    체제 분할선을 정하려면 각 구간에서 실제로 쓸 수 있는 표본이 얼마인지 알아야 한다.
    2026-09-04에 ufc.stats로 센 값(2025-08 이후 판정 라운드 489개)은 **잘못된 분모**였다.
    ufc.stats는 라운드별 객관 지표(유효타·테이크다운)를 주는 소스이고 2026-03-07에서 멈춘다.
    그러나 %GRR·Kappa·라쉬 모형이 요구하는 것은 **심판 점수**뿐이고, 그건 mmadecisions에 있다.

    Phase 2(변동 분해)와 Phase 3(대리 참값 모델)은 필요한 소스가 다르므로
    데이터 종료 시점도 다르다. 이 스크립트는 Phase 2 쪽 표본을 센다.

입력  : mmad_crawl.py의 출력 (scores_long.csv, decisions.csv)
출력  : 표준출력 + --report 경로에 마크다운 보고서

사용법
    python 체제C_표본재집계.py --data ./run --report ../10_일자별/YYYY-MM-DD/체제C_표본.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# 분할선 후보. 근거는 의사결정_기록 §8 참조.
BOUNDARIES = [
    ("2024-11-01", "2024-11 (반칙 규정 시행)",
     "12-6 엘보 해금 등. 채점 기준 변경이 아니므로 자체 원칙상 공변량 대상"),
    ("2025-01-01", "2025-01 (연도 경계)",
     "규정상 근거 없음. 후보에서 제외됨"),
    ("2025-08-06", "2025-08 (impact→damage)",
     "채점 기준 문구 변경. 원칙상 유일한 분할선 후보"),
]


def load(data_dir: Path) -> pd.DataFrame:
    s = pd.read_csv(data_dir / "scores_long.csv")
    d = pd.read_csv(data_dir / "decisions.csv")
    df = s.merge(d[["decision_id", "event_date", "event_name"]], on="decision_id", how="left")
    df["event_date"] = pd.to_datetime(df["event_date"], format="%B %d, %Y", errors="coerce")
    return df


def summarize(df: pd.DataFrame, since: str | None = None) -> dict:
    sub = df if since is None else df[df.event_date >= since]
    return {
        "판정 경기": sub.decision_id.nunique(),
        "판정 라운드": sub.groupby(["decision_id", "round"]).ngroups,
        "심판×라운드 행": len(sub),
        "고유 심판": sub.judge_id.nunique(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    df = load(args.data)
    lo, hi = df.event_date.min(), df.event_date.max()

    lines: list[str] = []
    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    out("# 체제 C 표본 재집계 — mmadecisions 기준")
    out()
    out(f"- 수집 범위: **{lo:%Y-%m-%d} ~ {hi:%Y-%m-%d}** (UFC 이벤트만)")
    out(f"- 이벤트 {df.event_name.nunique():,} / 판정 경기 {df.decision_id.nunique():,} "
        f"/ 심판×라운드 {len(df):,}행")
    out()
    out("심판 점수는 판정까지 간 경기에만 존재한다. 아래 '판정 라운드'가 Phase 2의 실사용 표본이다.")
    out()

    out("## 분할선 후보별 표본 (해당 시점 이후)")
    out()
    out("| 분할선 | 판정 경기 | 판정 라운드 | 심판×라운드 | 고유 심판 |")
    out("|---|---:|---:|---:|---:|")
    for date, label, _ in BOUNDARIES:
        r = summarize(df, date)
        out(f"| {label} | {r['판정 경기']:,} | **{r['판정 라운드']:,}** | "
            f"{r['심판×라운드 행']:,} | {r['고유 심판']:,} |")
    out()
    for date, label, note in BOUNDARIES:
        out(f"- **{label}** — {note}")
    out()

    out("## 연도별")
    out()
    out("| 연도 | 판정 경기 | 판정 라운드 | 고유 심판 |")
    out("|---|---:|---:|---:|")
    for y, g in df.groupby(df.event_date.dt.year):
        out(f"| {int(y)} | {g.decision_id.nunique():,} | "
            f"{g.groupby(['decision_id','round']).ngroups:,} | {g.judge_id.nunique():,} |")
    out()

    out("## 데이터 품질")
    out()
    jpd = df.groupby("decision_id").judge_id.nunique().value_counts().sort_index()
    out(f"- 판정당 심판 수: " + ", ".join(f"{k}명 {v}경기" for k, v in jpd.items()))
    rpd = df.groupby("decision_id")["round"].max().value_counts().sort_index()
    out(f"- 경기당 라운드 수: " + ", ".join(f"{k}R {v}경기" for k, v in rpd.items()))
    out(f"- 날짜 결측: {df.event_date.isna().sum()}행")
    out(f"- 점수 범위: {df.score_a.min()}~{df.score_a.max()} / {df.score_b.min()}~{df.score_b.max()}")
    out(f"- 심판 이름 고유값 {df.judge_name.nunique():,} vs 심판 ID 고유값 {df.judge_id.nunique():,} "
        f"({'일치 — 동명이인 문제 없음' if df.judge_name.nunique() == df.judge_id.nunique() else '불일치 — 확인 필요'})")
    out()

    out("## 주의")
    out()
    out("- 이 집계는 **2025~2026 UFC만** 수집한 것이다. 2024-11 분할선의 표본은 "
        "2024-11~12 구간이 빠져 있어 과소집계다. 전 구간 비교에는 2024년 수집이 필요하다.")
    out("- ufc.stats 기준 489라운드(2026-09-04 집계)와 직접 비교하면 안 된다. "
        "그쪽은 객관 지표 소스이고 2026-03-07에서 멈춘다.")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n보고서 저장: {args.report}")


if __name__ == "__main__":
    main()
