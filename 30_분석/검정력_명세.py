#!/usr/bin/env python3
"""
검정력_명세.py — 9/9 순열검정(경기내_재현성.py §2-1)의 검정력 계산을 가정을 전부 드러내고 다시 계산한다.

왜: W04 보고서에 "심판 간 소수의견률 표준편차 0.04 미만이면 검출 불가"라고 적었는데, 9/9 표에서
    τ=0.04 의 검출력은 34% 다. '검출 불가'가 아니라 '검출력 34%'가 맞다. 또 9/9 계산은 600회 시행이라
    몬테카를로 오차(±2%p)가 있고, 대립가설의 분포(정규 절단)·심판 집합(갈린 라운드 ≥25)·통계량(비율 SD)이
    문서에 명시돼 있지 않았다. 이 스크립트는 그 명세를 적고, 시행 수를 늘리고, 관측치와 양립하는 τ 의
    범위(검정 뒤집기)까지 수치로 낸다.

가정 (사전 고정, 2026-10-30)
    표본      L1·L2·L3 (mmadata), 갈린 라운드(2-1) 전부
    심판 집합 갈린 라운드 참여 ≥ MIN_SPLITS (주 25; 민감도 15·50)
    통계량    심판별 소수의견 비율의 표준편차(ddof=1)
    귀무분포  갈린 라운드마다 소수의견 딱지를 3명 중 1명에게 무작위 배정, PERM 회
    대립가설  심판 j 의 소수의견 확률 p_j ~ N(1/3, τ²) 을 [0.02, 0.98] 로 절단 (9/9 와 동일);
              민감도로 평균 1/3·표준편차 τ 인 베타분포
    기각      시뮬레이션 SD ≥ 귀무분포 95 백분위수
    시행      τ 격자 0.005 간격, 각 TRIALS 회

    python 30_분석/검정력_명세.py --data 20_원본보관/데이터원본/mmadecisions_2014-2024 \
        20_원본보관/데이터원본/mmadecisions_2025-2026 --out 10_일자별/2026-10-30/검정력_명세.md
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

SEED = 20261030
PERM = 4000
TRIALS = 4000
TAU_GRID = np.round(np.arange(0.0, 0.1201, 0.005), 3)
TAU_TABLE = [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]
MIN_SPLITS = 25
MIN_SPLITS_SENS = (15, 50)


def split_rounds(df: pd.DataFrame) -> pd.DataFrame:
    L3 = md.subset(df, "L1", "L2", "L3").copy()
    L3["fav_a"] = (L3.diff_raw > 0).astype(int)
    L3["n_a"] = L3.groupby("round_key")["fav_a"].transform("sum")
    sp = L3[L3.n_a.isin([1, 2])].copy()
    sp["minority"] = np.where(sp.n_a == 2, 1 - sp.fav_a, sp.fav_a)
    return L3, sp


def null_sd(sp, judges, perm, rng):
    idx = {j: i for i, j in enumerate(judges.judge_id)}
    rounds = np.array([g.to_numpy() for _, g in sp.groupby("round_key")["judge_id"]])  # (R,3)
    codes = np.vectorize(lambda j: idx.get(j, -1))(rounds)                                # (R,3) 집합 밖 = -1
    n = judges["갈린라운드"].to_numpy(float)
    nj = len(judges)
    out = np.empty(perm)
    for b in range(perm):
        pick = codes[np.arange(len(codes)), rng.integers(3, size=len(codes))]
        cnt = np.bincount(pick[pick >= 0], minlength=nj)
        out[b] = (cnt / n).std(ddof=1)
    return out


def power_curve(n_arr, crit, taus, trials, rng, dist="normal"):
    """τ별 검출력과 시뮬레이션 SD 의 5/50/95 백분위."""
    rows = []
    m = 1 / 3
    for tau in taus:
        if tau == 0:
            pj = np.full((trials, len(n_arr)), m)
        elif dist == "normal":
            pj = np.clip(rng.normal(m, tau, (trials, len(n_arr))), 0.02, 0.98)
        else:  # beta, mean m, sd tau
            v = tau ** 2
            k = m * (1 - m) / v - 1
            pj = rng.beta(m * k, (1 - m) * k, (trials, len(n_arr)))
        k_ = rng.binomial(n_arr.astype(int), pj)
        sd = (k_ / n_arr).std(axis=1, ddof=1)
        rows.append({"tau": tau, "power": (sd >= crit).mean(),
                     "q05": np.percentile(sd, 5), "q50": np.percentile(sd, 50), "q95": np.percentile(sd, 95)})
    return pd.DataFrame(rows)


def interp_tau(pc, target):
    """검출력이 target 에 처음 닿는 τ (선형 보간)."""
    t, p = pc.tau.to_numpy(), pc.power.to_numpy()
    for i in range(1, len(t)):
        if p[i - 1] < target <= p[i]:
            return t[i - 1] + (target - p[i - 1]) / (p[i] - p[i - 1]) * (t[i] - t[i - 1])
    return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)

    df = md.load(a.data)
    L3, sp = split_rounds(df)
    n_rounds, n_split = L3.round_key.nunique(), sp.round_key.nunique()
    agg = sp.groupby("judge_id").agg(갈린라운드=("minority", "size"), 소수의견=("minority", "sum")).reset_index()
    agg["비율"] = agg.소수의견 / agg.갈린라운드

    L = []; o = L.append
    o("# 검정력 명세 — 동료 불일치 순열검정(9/9)이 잡을 수 있는 심판 간 차이의 크기")
    o(""); o(f"생성: `30_분석/검정력_명세.py`, {datetime.now():%Y-%m-%d %H:%M}, 시드 {SEED}. 손으로 옮긴 숫자 없음.")
    o(""); o("## 0. 결론")
    results = {}
    for ms in (MIN_SPLITS,) + MIN_SPLITS_SENS:
        J = agg[agg.갈린라운드 >= ms].reset_index(drop=True)
        n_arr = J.갈린라운드.to_numpy(float)
        obs_sd = J.비율.std(ddof=1)
        ns = null_sd(sp, J, PERM, rng)
        crit = np.percentile(ns, 95)
        p_val = (ns >= obs_sd).mean()
        pc_n = power_curve(n_arr, crit, TAU_GRID, TRIALS, rng, "normal")
        pc_b = power_curve(n_arr, crit, TAU_GRID, TRIALS, rng, "beta")
        # 관측 SD 와 양립하는 τ (시뮬레이션 SD 의 5~95% 안에 관측값이 들어오는 τ)
        compat = pc_n[(pc_n.q05 <= obs_sd) & (obs_sd <= pc_n.q95)].tau
        # 적률 추정: 관측 분산 − 이항 분산 평균
        binom = (1 / 3 * 2 / 3 / n_arr).mean()
        tau_mm = float(np.sqrt(max(obs_sd ** 2 - binom, 0)))
        results[ms] = dict(J=J, n_arr=n_arr, obs_sd=obs_sd, crit=crit, p=p_val, null_med=np.median(ns),
                           pc_n=pc_n, pc_b=pc_b, compat=(compat.min(), compat.max()) if len(compat) else (np.nan, np.nan),
                           tau_mm=tau_mm, t50=interp_tau(pc_n, 0.5), t80=interp_tau(pc_n, 0.8), t95=interp_tau(pc_n, 0.95))

    R = results[MIN_SPLITS]
    o(f"- 표본: L3 {n_rounds:,} 라운드, 갈린 라운드 {n_split:,}개, 심판 집합 갈린 라운드 ≥{MIN_SPLITS} 인 **{len(R['J'])}명** (전체 {len(agg)}명).")
    o(f"- 관측 SD {R['obs_sd']:.4f}, 귀무 중앙값 {R['null_med']:.4f}, 귀무 95 백분위 {R['crit']:.4f}, p = {R['p']:.3f} (순열 {PERM:,}회; 9/9 값 0.0670/0.0611/0.0758/0.242 와 대조).")
    o(f"- **검출력(정규 절단, {TRIALS:,}회)**: τ=0.02 → {100*R['pc_n'].set_index('tau').power[0.02]:.0f}%, 0.04 → {100*R['pc_n'].set_index('tau').power[0.04]:.0f}%, 0.06 → {100*R['pc_n'].set_index('tau').power[0.06]:.0f}%, 0.08 → {100*R['pc_n'].set_index('tau').power[0.08]:.0f}%.")
    o(f"- 검출력 50% 에 닿는 τ ≈ **{R['t50']:.3f}**, 80% ≈ **{R['t80']:.3f}**, 95% ≈ {R['t95']:.3f}.")
    o(f"- 관측 SD 와 양립하는 τ 범위(검정 뒤집기 — 자료가 배제하지 못하는 τ 이며, 그 이하를 '잡을 수 없다'는 뜻은 아니다): **{R['compat'][0]:.3f} ~ {R['compat'][1]:.3f}**; 적률 추정 τ̂ = {R['tau_mm']:.3f}.")
    o(f"- 표현: 가정한 효과 구조(1절)에서 τ ≈ {R['t80']:.2f} 부근부터 약 80% 의 검정력을 보였고, 더 작은 차이에 대해서는 검정력이 낮았다(τ = 0.04 에서 {100*R['pc_n'].set_index('tau').power[0.04]:.0f}%). 검출 가능·불가능을 나누는 절대 경계는 아니다. W04 의 \"0.04 미만이면 검출 불가\" 는 이 점에서 틀린 표현이었다.")
    o(""); o("## 1. 가정 명세")
    o(""); o("| 항목 | 내용 |"); o("|---|---|")
    o(f"| 표본 | L1·L2·L3 누적(mmadata), 갈린 라운드(2-1) {n_split:,}개 |")
    o(f"| 심판 집합 | 갈린 라운드 참여 ≥{MIN_SPLITS} (주), ≥{MIN_SPLITS_SENS[0]}·≥{MIN_SPLITS_SENS[1]} (민감도) |")
    o("| 통계량 | 심판별 소수의견 비율의 표준편차 (ddof=1) |")
    o(f"| 귀무분포 | 갈린 라운드마다 소수의견을 3명 중 1명에게 무작위 배정, {PERM:,}회 |")
    o("| 대립가설 | p_j ~ N(1/3, τ²) 절단 [0.02, 0.98] (9/9 와 동일); 민감도: 평균 1/3·SD τ 베타분포 |")
    o("| 기각 | 시뮬레이션 SD ≥ 귀무 95 백분위 (단측 5%) |")
    o(f"| 시행 | τ 0~0.12, 0.005 간격, 각 {TRIALS:,}회 (MC 표준오차 ≤ {100*np.sqrt(0.25/TRIALS):.1f}%p); 9/9 는 600회 (≤ {100*np.sqrt(0.25/600):.1f}%p) |")
    o("| 9/9 와 다른 점 | 시드·시행 수·τ 격자. 9/9 는 순열 루프와 같은 난수열을 이어 썼고 여기서는 시드를 새로 고정 |")
    o(""); o("## 2. 검출력 표 (주 심판 집합)")
    o(""); o("| τ (심판 간 SD) | p_j 의 ±2τ 범위 | 검출력 정규절단 | 검출력 베타 | 9/9 값 |"); o("|---:|---|---:|---:|---:|")
    old = {0.02: "9%", 0.04: "34%", 0.06: "82%", 0.08: "98%", 0.10: "100%"}
    pn, pb = R["pc_n"].set_index("tau"), R["pc_b"].set_index("tau")
    for t in TAU_TABLE:
        o(f"| {t:.2f} | {100*(1/3-2*t):.0f}~{100*(1/3+2*t):.0f}% | **{100*pn.power[t]:.0f}%** | {100*pb.power[t]:.0f}% | {old.get(t, '—')} |")
    o(""); o("## 3. 심판 집합 민감도")
    o(""); o("| 최소 갈린 라운드 | 심판 수 | 관측 SD | 귀무 95% | p | 검출력 τ=0.04 | τ=0.06 | 80% 검출력 τ | 양립 τ 범위 | τ̂(적률) |"); o("|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for ms, r in results.items():
        pn_ = r["pc_n"].set_index("tau")
        o(f"| ≥{ms} | {len(r['J'])} | {r['obs_sd']:.4f} | {r['crit']:.4f} | {r['p']:.3f} | {100*pn_.power[0.04]:.0f}% | {100*pn_.power[0.06]:.0f}% | {r['t80']:.3f} | {r['compat'][0]:.3f}~{r['compat'][1]:.3f} | {r['tau_mm']:.3f} |")
    o(""); o("## 4. τ 격자 전체 (주 집합, 정규 절단)")
    o(""); o("| τ | 검출력 | 시뮬 SD 5% | 50% | 95% | 관측 SD 포함 |"); o("|---:|---:|---:|---:|---:|:--:|")
    for _, r in R["pc_n"].iterrows():
        inc = "○" if r.q05 <= R["obs_sd"] <= r.q95 else ""
        o(f"| {r.tau:.3f} | {100*r.power:.1f}% | {r.q05:.4f} | {r.q50:.4f} | {r.q95:.4f} | {inc} |")
    o(""); o("## 5. 심판 집합 (주) — 갈린 라운드 수 분포")
    n_arr = R["n_arr"]
    o(""); o(f"- {len(n_arr)}명, 갈린 라운드 합 {int(n_arr.sum()):,} (전체 갈린 심판×라운드 {len(sp):,} 의 {100*n_arr.sum()/len(sp):.1f}%), 중앙값 {np.median(n_arr):.0f}, 최소 {n_arr.min():.0f}, 최대 {n_arr.max():.0f}.")
    o(""); o("## 6. 읽는 법")
    o(""); o("- '양립 τ 범위' 는 검정 뒤집기(test inversion)다: 그 τ 에서 시뮬레이션 SD 의 5~95% 구간이 관측 SD 를 포함하면 자료가 그 τ 를 배제하지 못한다는 뜻이다. τ=0 도 포함된다(p=0.24 와 같은 말).")
    o("- 적률 추정 τ̂ 는 관측 분산에서 이항 표집 분산의 평균을 뺀 값의 제곱근이다. 점추정일 뿐 구간은 위 범위를 쓴다.")
    o("- 소수의견 확률 1/3±2τ 는 '심판 100명 중 95명이 이 범위 안' 정도의 뜻이다. τ=0.04 면 25~41%.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
