#!/usr/bin/env python3
"""규정 체제 분할선 후보별 표본 규모를 집계한다.

심판 점수는 **판정까지 간 경기에만** 존재한다. 따라서 체제별 실사용 표본은
총 라운드가 아니라 '판정 라운드'다. 이 스크립트는 둘을 함께 출력한다.

사용법:
    python 30_분석/체제분할_표본점검.py
    python 30_분석/체제분할_표본점검.py 20_원본보관/데이터원본/ufc_stats_20260903.rda

의존성: pyreadr, pandas
    pip install pyreadr pandas

배경은 00_기획/의사결정_기록.md §8 재검토 절 참조.
"""

import sys
from pathlib import Path

import pandas as pd
import pyreadr

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RDA = ROOT / "20_원본보관" / "데이터원본" / "ufc_stats.rda"

# 분할선 후보. (라벨, 시작일, 종료일)
CANDIDATES = [
    ("A   ~2016-12",            "1900-01-01", "2016-12-31"),
    ("B   2017-01 ~ 2024-10",   "2017-01-01", "2024-10-31"),
    ("C1  2024-11 ~  (후보1)",  "2024-11-01", "2100-01-01"),
    ("B*  2017-01 ~ 2025-08-05","2017-01-01", "2025-08-05"),
    ("C2  2025-08-06 ~ (후보2)","2025-08-06", "2100-01-01"),
]


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"데이터 없음: {path}")
    df = pyreadr.read_r(str(path))["ufc_stats"]
    df["fight_date"] = pd.to_datetime(df["fight_date"])
    df["last_round"] = pd.to_numeric(df["last_round"], errors="coerce")
    # scheduled_rounds 예: "3 Rnd (5-5-5)" -> 3
    df["sched_n"] = df["scheduled_rounds"].str.extract(r"^(\d+)\s*Rnd").astype(float)
    return df


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RDA
    df = load(path)

    # 행은 선수 x 라운드. 경기 참가자 단위로 접어 판정 여부를 판단한다.
    f = df.drop_duplicates(subset=["event", "fight_date", "fighter"])[
        ["event", "fight_date", "fighter", "last_round", "sched_n"]
    ].copy()
    # 풀라운드 소화 = 판정으로 갈 수 있었던 경기 (최종 라운드 피니시는 과대계상)
    f["distance"] = (f.last_round == f.sched_n) & f.sched_n.notna()

    print(f"데이터: {path}")
    print(f"기간  : {df.fight_date.min().date()} ~ {df.fight_date.max().date()}")
    print(f"전체  : {len(df) // 2:,} 라운드 / {df.event.nunique():,} 이벤트\n")

    head = f"{'구간':26s} {'총라운드':>9s} {'경기':>7s} {'판정경기':>9s} {'판정라운드':>11s}"
    print(head)
    print("-" * len(head))
    for label, lo, hi in CANDIDATES:
        m = (f.fight_date >= lo) & (f.fight_date <= hi)
        s = f[m]
        fights = len(s) // 2
        dist_f = int(s.distance.sum()) // 2
        dist_r = int(s.loc[s.distance, "sched_n"].sum()) // 2
        tot_r = int(((df.fight_date >= lo) & (df.fight_date <= hi)).sum()) // 2
        pct = dist_f / fights * 100 if fights else 0
        print(f"{label:26s} {tot_r:9,d} {fights:7,d} {dist_f:6,d}({pct:4.1f}%) {dist_r:11,d}")

    print("\n판정 라운드가 심판 점수를 실제로 얻을 수 있는 표본이다.")
    print("이 수치를 보고 2025-08을 별도 체제로 분할할지, 개입으로 검정할지 정한다.")


if __name__ == "__main__":
    main()
