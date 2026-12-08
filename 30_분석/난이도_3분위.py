"""
난이도_3분위.py — 난이도별 갈린 라운드 비율 (객관 지표 축 / 팬 축), L3 표본 하나로

왜: 보고서 주 지표를 '라운드 갈림 비율'로 통일했으므로, 팬 기준 난이도도 소수의견률이 아니라
    갈림 비율로 내야 한다. 손으로 ×3 하지 않고 스크립트로 뽑는다 (보고서_검토 2026-10-02 항목 2).
로직은 재검토_2026-09-16.py §C 와 같다 (3분위 경계, minority 정의). 소수의견률도 참고로 같이 낸다.

    python 30_분석/난이도_3분위.py --data 20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --panel 30_분석/출력/panel_judge_round.csv --report 10_일자별/2026-10-02/난이도_3분위.md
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


def minority_flag(d: pd.DataFrame) -> pd.Series:
    w = np.sign(d["diff_raw"])
    others = d.assign(_w=w).groupby("round_key")["_w"].transform("sum") - w
    return ((others.abs() == 2) & (np.sign(others) != w)).astype(float)


def tier_table(d: pd.DataFrame, col: str, labels: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    rounds = d.drop_duplicates("round_key")
    q = rounds[col].quantile([1 / 3, 2 / 3]).values
    d = d.copy()
    d["tier"] = pd.cut(d[col], [-np.inf, q[0], q[1], np.inf], labels=labels)
    rows = []
    for t in labels:
        s = d[d.tier == t]
        rows.append({"난이도": t, "라운드": s.round_key.nunique(),
                     "갈린 라운드 비율": s.groupby("round_key")["minority"].max().mean(),
                     "심판 소수의견률": s.minority.mean()})
    return pd.DataFrame(rows), q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()

    raw = md.load(a.data)
    L3 = md.subset(raw, "L1", "L2", "L3")
    n_l3 = L3.round_key.nunique()

    pan = pd.read_csv(a.panel)
    pan["sig_diff"] = pan["significant_strikes_landed_a"] - pan["significant_strikes_landed_b"]
    pan["sig_tot"] = pan["significant_strikes_landed_a"] + pan["significant_strikes_landed_b"]
    pan["round_key"] = pan["decision_id"].astype(str) + "_R" + pan["round"].astype(str)
    rk = pan.drop_duplicates("round_key")[["round_key", "sig_diff", "sig_tot"]]

    # 객관 지표 축
    d3 = L3.merge(rk, on="round_key", how="inner")
    d3["minority"] = minority_flag(d3)
    d3["closeness"] = d3["sig_diff"].abs() / d3["sig_tot"].replace(0, np.nan)
    d3 = d3[d3.closeness.notna()]
    obj, qo = tier_table(d3, "closeness", ["접전 (유효타 차 작음)", "중간", "일방적 (차 큼)"])

    # 팬 축 (같은 L3 표본 안에서)
    fan = md.load_fan(a.data)
    wf, info = md.attach_fan(raw, fan)
    wf3 = wf[wf.round_key.isin(L3.round_key)].copy()
    wf3["minority"] = minority_flag(wf3)
    wf3["fan_close"] = (wf3["fan_lean"] - 0.5).abs()
    fn, qf = tier_table(wf3, "fan_close", ["접전 (팬)", "중간 (팬)", "일방적 (팬)"])

    both = wf3.drop_duplicates("round_key").merge(rk, on="round_key")
    both["closeness"] = both["sig_diff"].abs() / both["sig_tot"].replace(0, np.nan)
    rho = stats.spearmanr(both["fan_close"], both["closeness"], nan_policy="omit").statistic

    def fmt(df):
        L = ["| 난이도 | 라운드 | 갈린 라운드 비율 | (참고) 심판 소수의견률 = 갈림 비율 × 1/3 |", "|---|---:|---:|---:|"]
        for r in df.itertuples():
            L.append(f"| {r.난이도} | {r.라운드:,} | **{100*r._3:.1f}%** | {100*r._4:.1f}% |")
        return L

    o_ratio = obj.iloc[0]["갈린 라운드 비율"] / obj.iloc[2]["갈린 라운드 비율"]
    f_ratio = fn.iloc[0]["갈린 라운드 비율"] / fn.iloc[2]["갈린 라운드 비율"]
    L = ["# 난이도 3분위 — 갈린 라운드 비율 (L3 표본 하나로)", "",
         f"생성: `30_분석/난이도_3분위.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음.",
         f"표본: 3인 완비 L3 {n_l3:,}라운드. 객관 지표 축은 그중 패널에 붙은 {d3.round_key.nunique():,}라운드, 팬 축은 팬 채점이 있는 {wf3.round_key.nunique():,}라운드.",
         "", "## 1. 객관 지표 축 — 유효타 차의 절댓값 ÷ 유효타 합 (심판 결과와 무관)", ""]
    L += fmt(obj)
    L += ["", f"접전/일방적 갈림 비율 비 = **{o_ratio:.1f}배** (3분위 경계 {qo[0]:.3f}, {qo[1]:.3f})", "",
          "## 2. 팬 축 — 팬 기울기의 0.5 로부터의 거리 (팬은 공식 결과 뒤 제출)", ""]
    L += fmt(fn)
    L += ["", f"접전/일방적 갈림 비율 비 = **{f_ratio:.0f}배** (3분위 경계 {qf[0]:.3f}, {qf[1]:.3f})",
          f"팬 커버리지: {info}", "",
          f"두 난이도 축의 순위상관 ρ = **{rho:.3f}** (라운드 {len(both):,})", "",
          "소수의견률 열은 정의상 갈림 비율의 1/3 이다 (2-1 라운드에서 소수는 셋 중 하나). 보고서에는 갈림 비율만 쓴다."]
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
