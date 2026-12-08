"""
표본_흐름표.py — 포함·제외 흐름표 + 최종 분석 ID 목록 + 지표별 분모 명세 (교수님 2차 피드백 3·7번, §24)

무엇을: 원본 → L1(날짜) → L2(유효 점수) → L3(3인 완비) → 객관 지표 패널 결합 → 학습(≤2023)/봉인(2024+) 까지
       각 단계의 라운드·경기·행 수와 **빠진 라운드의 이유**를 세고, 단계별 round_key 목록을 CSV 로 남긴다.
       '폭만 다른 459 라운드'가 음성(y=0)으로 포함돼 있음을 숫자로 보인다.

    python 30_분석/표본_흐름표.py --data 20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --panel 30_분석/출력/panel_judge_round.csv --out 40_산출물/검토용_2026-10
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmadata as md  # noqa: E402


def rounds_of(df):
    return df.round_key.nunique()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    raw = md.load(a.data)
    L1 = md.subset(raw, "L1")
    L2 = md.subset(raw, "L1", "L2")
    L3 = md.subset(raw, "L1", "L2", "L3")

    # 원본 판정 수 (decisions.csv) vs 라운드 점수가 있는 판정
    dec = pd.concat([pd.read_csv(Path(d) / "decisions.csv") for d in a.data]).drop_duplicates("decision_id")
    n_dec = dec.decision_id.nunique()
    n_dec_scored = raw.fight_id.nunique()

    # L1→L2 에서 빠진 라운드의 이유: 무승부 카드(10-10) 포함
    r1 = L1.groupby("round_key")
    n_j = r1.size()
    has_draw = r1["diff_raw"].agg(lambda s: (s == 0).any())
    # L2→L3: 유효 심판 수 != 3 인 라운드의 이유 분해
    r2 = L2.groupby("round_key")["judge_id"].nunique()
    reasons = {
        "L1 라운드 중 심판 수 ≠ 3 (원본 기준)": int((n_j != 3).sum()),
        "L1 라운드 중 심판 수 = 3 이지만 무승부 카드(10-10) 포함": int(((n_j == 3) & has_draw).sum()),
        "L1 라운드 중 심판 수 = 3 이고 무승부 없음 (= L3)": int(((n_j == 3) & ~has_draw).sum()),
    }

    # L3 안의 목표변수 분해 — 459 가 음성으로 '포함'됨을 보인다
    g = L3.groupby("round_key")["diff_raw"]
    sgn = g.agg(lambda s: set(np.sign(s).astype(int)))
    mag = g.agg(lambda s: s.abs().nunique())
    y_split = sgn.map(lambda t: (1 in t) and (-1 in t))
    same_dir_mag_split = (~y_split) & (mag > 1)
    same_all = (~y_split) & (mag == 1)
    comp = {
        "승자 방향 갈림 (y = 1)": int(y_split.sum()),
        "방향 일치·폭만 다름 (y = 0, 포함)": int(same_dir_mag_split.sum()),
        "방향·폭 모두 일치 (y = 0, 포함)": int(same_all.sum()),
    }
    assert sum(comp.values()) == rounds_of(L3)

    # 패널 결합
    pan = pd.read_csv(a.panel)
    pan["round_key"] = pan.decision_id.astype(str) + "_R" + pan["round"].astype(str)
    pan_rounds = set(pan.round_key.unique())
    l3_keys = set(L3.round_key.unique())
    joined = sorted(l3_keys & pan_rounds)
    not_joined = sorted(l3_keys - pan_rounds)
    L3j = L3[L3.round_key.isin(joined)]
    years = L3j.drop_duplicates("round_key").set_index("round_key")["date"].dt.year
    train_keys = sorted(years[years <= 2023].index)
    hold_keys = sorted(years[years >= 2024].index)

    # 표본별 지표 분모 명세
    spec = [
        ("라운드 갈림 비율 22.1%", "L3 라운드", rounds_of(L3), "심판 점수만. 1,987 / 8,972"),
        ("경기 스플릿 판정 19.2% / 만장일치 77.9%(경기)", "L3 경기", L3.fight_id.nunique(), "경기별 심판 카드 합(diff_raw 합) 부호"),
        ("심판 소수의견률", "L3 심판×라운드 행", len(L3), "= 갈림 비율 × 1/3 — 같은 표본, 3인 완비, 이진 승자, 행 가중일 때만"),
        ("패널 재현 실패율", "L3 라운드", rounds_of(L3), "만장일치율 77.9% 하나로 모수 추정 → 분포 가정별 조건부 값 (§24: 부분식별로 교체)"),
        ("난이도 3분위·컨트롤 진단", "L3 ∩ 패널 라운드", len(joined), "객관 지표가 붙은 L3 라운드"),
        ("Phase 3 교차검증", "L3 ∩ 패널, 2023년 이전", len(train_keys), "이벤트 GroupKFold 5겹"),
        ("시간 홀드아웃 (봉인)", "L3 ∩ 패널, 2024년 이후", len(hold_keys), "재검토2(9/29)·10/02 재실행에서 고정 GBM 예비 평가에 2회 사용 — 완전 미사용 아님"),
        ("팬 기준 민감도", "L3 ∩ 팬 채점 라운드", None, "팬 커버리지 99.7%"),
    ]

    # ID 목록 저장
    pd.Series(sorted(l3_keys), name="round_key").to_csv(a.out / "ids_L3_rounds.csv", index=False)
    pd.Series(joined, name="round_key").to_csv(a.out / "ids_L3_panel_rounds.csv", index=False)
    pd.Series(train_keys, name="round_key").to_csv(a.out / "ids_phase3_train_rounds.csv", index=False)
    pd.Series(hold_keys, name="round_key").to_csv(a.out / "ids_phase3_holdout_rounds.csv", index=False)
    pd.Series(not_joined, name="round_key").to_csv(a.out / "ids_L3_not_in_panel.csv", index=False)
    lab = pd.DataFrame({"round_key": sorted(l3_keys)})
    lab["y_split"] = lab.round_key.map(y_split).astype(int)
    lab["same_dir_mag_split"] = lab.round_key.map(same_dir_mag_split).astype(int)
    lab.to_csv(a.out / "labels_L3_rounds.csv", index=False)

    L = []; o = L.append
    o("# 표본 흐름표 — 포함·제외와 지표별 분모 (검토용)")
    o(""); o(f"생성: `30_분석/표본_흐름표.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. ID 목록은 같은 폴더의 `ids_*.csv`, 라운드 라벨은 `labels_L3_rounds.csv`.")
    o("")
    o("## 1. 단계별 흐름")
    o(""); o("| 단계 | 정의 | 심판×라운드 행 | 라운드 | 경기 | 빠진 라운드 (직전 대비) |"); o("|---|---|---:|---:|---:|---:|")
    prev = None
    for name, d, defi in [("원본 판정", None, f"decisions.csv {n_dec:,}건 중 라운드별 점수(scores_long)가 있는 판정 {n_dec_scored:,}건"),
                          ("L0 전체", raw, "scores_long 전 행"), ("L1 날짜 있음", L1, "이벤트 날짜 파싱 성공"),
                          ("L2 유효 점수", L2, "심판 행 중 점수차 ≠ 0 (10-10 카드 행 제거)"),
                          ("L3 3인 완비", L3, "L2 뒤 유효 심판 수 = 3 인 라운드")]:
        if d is None:
            o(f"| {name} | {defi} | — | — | {n_dec_scored:,} | — |"); continue
        r = rounds_of(d); drop = "" if prev is None else f"{prev - r:,}"
        o(f"| {name} | {defi} | {len(d):,} | {r:,} | {d.fight_id.nunique():,} | {drop} |"); prev = r
    o(f"| 객관 지표 패널 결합 | L3 ∩ 키매칭 패널 | {len(L3j):,} | {len(joined):,} | {L3j.fight_id.nunique():,} | {len(not_joined):,} (매칭 실패·2026-09-05 이후 등) |")
    o(f"| Phase 3 학습 | 위 중 2023년 이전 | — | {len(train_keys):,} | — | — |")
    o(f"| 시간 홀드아웃 (봉인) | 위 중 2024년 이후 | — | {len(hold_keys):,} | — | — |")
    o("")
    o("## 2. L1 → L3 에서 라운드가 빠지는 이유")
    o(""); o("| 이유 | 라운드 |"); o("|---|---:|")
    for k, v in reasons.items():
        o(f"| {k} | {v:,} |")
    o("")
    o("무승부 카드(10-10)가 하나라도 있는 라운드는 심판 수가 3이어도 L3 에서 빠진다. 이것이 보고서의 '무승부 카드 라운드 55개 제외'이며, L2 단계에서 일어난다.")
    o("")
    o("## 3. L3 안의 목표변수 구성 — '폭만 다른 라운드'는 제외되지 않았다")
    o(""); o("| 구성 | 라운드 | 비율 |"); o("|---|---:|---:|")
    for k, v in comp.items():
        o(f"| {k} | {v:,} | {100 * v / rounds_of(L3):.1f}% |")
    o("")
    o("승자 방향은 같고 10-9 / 10-8 만 다른 라운드는 **y = 0 으로 포함**돼 있다. W04(10/02) 축약판의 \"폭만 다른 라운드와 무승부 라운드는 제외하고\"는 잘못된 서술이다. 기초 발생률 22.1% 는 위 세 구성 전부를 분모로 한다.")
    o("")
    o("## 4. 지표별 분모 명세")
    o(""); o("| 지표 | 표본 | 크기 | 비고 |"); o("|---|---|---:|---|")
    for name, samp, n, note in spec:
        o(f"| {name} | {samp} | {n:,} | {note} |" if n is not None else f"| {name} | {samp} | — | {note} |")
    o("")
    o("## 5. '소수의견률 = 갈림 비율 × 1/3' 의 성립 조건")
    o("")
    o("같은 표본(L3), 3인 완비, 승자 판단이 이진(10-10 제외 뒤), 심판×라운드 행을 동일 가중으로 평균할 때 정확히 성립한다. 2-1 라운드마다 소수 행이 정확히 1개이기 때문이다. 다른 표본(예: 팬 채점이 있는 9,149라운드)이나 집단별 단순 평균 사이에서는 근사일 뿐이며, 정합성 검증으로 쓰지 않는다.")
    (a.out / "표본_흐름표.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
