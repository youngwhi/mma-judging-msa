#!/usr/bin/env python3
"""
패널_의존시나리오.py — 패널 내 공통 충격(심판 간 의존)을 넣으면 재현 실패율의 범위가 어떻게 달라지나
(의사결정_기록 §28-3 에 결과 전 고정)

모형
    라운드 성향 p ~ G (0.5 대칭, 형태 자유).
    한 패널의 실제 성향 q | p ~ Beta(pν, (1−p)ν), ν = (1−ρ)/ρ  →  E[q|p] = p, Var[q|p] = ρ·p(1−p).
    패널 안의 심판은 q 가 주어지면 독립. 서로 다른 패널은 p 가 주어지면 독립(충격을 공유하지 않음).
    ρ = p 조건부로 같은 패널 두 심판 표의 상관. ρ = 0 이면 기존 조건부 독립 모형(패널_부분식별.py).
관측 제약   S = P(3인 2-1 갈림) = E_G[3·E[q(1−q)|p]] = (1−ρ)·E_G[3p(1−p)]
목표량      R_3 = E_G[2·M_3(1−M_3)],  M_k(p) = E[m_k(q)|p]  (베타 적률로 정확 계산; p 의 다항식)
            R_5, R_7 = 관측 3인 패널 대 새 5·7인 패널의 승자 불일치

    python 30_분석/패널_의존시나리오.py --data <dir1> <dir2> --report 10_일자별/2026-11-29/패널_의존시나리오.md
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from math import comb
from pathlib import Path

import numpy as np
from numpy.polynomial import polynomial as Pn
from scipy import optimize, special

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmadata as md  # noqa: E402
from 패널_부분식별 import lp_bound  # noqa: E402

RHOS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.30]     # §28-3 고정
SEED = 20261129
MC_RHO, MC_N = 0.10, 2_000_000


def maj_poly(k):
    """m_k(q) = P(k인 다수결 A | q) 의 q 다항식 계수(오름차순)."""
    need = k // 2 + 1; c = np.zeros(k + 1)
    for j in range(need, k + 1):
        t = Pn.polymul(np.array([float(comb(k, j))]), Pn.polypow([0, 1], j)); t = Pn.polymul(t, Pn.polypow([1, -1], k - j))
        c = Pn.polyadd(c, t)
    return c


def M(p, k, rho):
    """M_k(p) = E[m_k(q) | p]. p 는 배열."""
    p = np.asarray(p, float); c = maj_poly(k)
    if rho == 0:
        return Pn.polyval(p, c)
    nu = (1 - rho) / rho
    mom = np.ones_like(p); out = np.full_like(p, c[0])
    for j in range(1, len(c)):
        mom = mom * (p * nu + (j - 1)) / (nu + (j - 1))      # E[q^j | p]
        out = out + c[j] * mom
    return out


def targets(p, rho):
    m3, m5, m7 = M(p, 3, rho), M(p, 5, rho), M(p, 7, rho)
    return {"R_3": 2 * m3 * (1 - m3), "R_5": m3 * (1 - m5) + (1 - m3) * m5, "R_7": m3 * (1 - m7) + (1 - m3) * m7}


def beta_alpha(S_eff):
    """Beta(α,α) 에서 E[3p(1−p)] = 3α / (2(2α+1)) = S_eff 인 α."""
    return 2 * S_eff / (3 - 4 * S_eff)


def beta_expect(f, al, n=40):
    """E_{p~Beta(α,α)}[f(p)] — 가우스-야코비 구적(다항식에 정확)."""
    x, w = special.roots_jacobi(n, al - 1, al - 1)
    return float(np.sum(w * f((x + 1) / 2)) / np.sum(w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    L3 = md.subset(md.load(a.data), "L1", "L2", "L3")
    g = L3.groupby("round_key")["diff_raw"].agg(lambda s: len(set(np.sign(s).astype(int))) > 1)
    S = float(g.mean()); n = len(g)
    grid = np.linspace(0, 1, 201)

    rows = []
    for rho in RHOS:
        S_eff = S / (1 - rho)                    # 독립이었다면 관측됐을 갈림 비율 = E_G[3p(1−p)]
        gS = (1 - rho) * 3 * grid * (1 - grid)
        T = targets(grid, rho)
        r = {"rho": rho, "S_eff": S_eff}
        for k in T:
            lo, slo = lp_bound(grid, T[k], gS, S, "min"); hi, shi = lp_bound(grid, T[k], gS, S, "max")
            r[k] = (lo, hi); r[k + "_sup"] = (slo, shi)
        al = beta_alpha(S_eff); r["alpha"] = al
        for k in T:
            r[k + "_beta"] = beta_expect(lambda p, k=k: targets(p, rho)[k], al)
        # 점검: 구적으로 제약이 재현되는가
        r["S_check"] = beta_expect(lambda p: (1 - rho) * 3 * p * (1 - p), al)
        rows.append(r)

    # 몬테카를로 검산 (ρ = MC_RHO, 베타 G)
    rng = np.random.default_rng(SEED)
    rr = next(x for x in rows if x["rho"] == MC_RHO); nu = (1 - MC_RHO) / MC_RHO
    p = np.clip(rng.beta(rr["alpha"], rr["alpha"], MC_N), 1e-12, 1 - 1e-12)
    q1 = rng.beta(p * nu, (1 - p) * nu); q2 = rng.beta(p * nu, (1 - p) * nu)
    v1 = rng.binomial(3, q1); v2 = rng.binomial(3, q2)
    S_mc = float(((v1 == 1) | (v1 == 2)).mean()); R_mc = float(((v1 >= 2) != (v2 >= 2)).mean())
    # 같은 패널 두 심판 표의 p 조건부 상관이 ρ 인지 (p 를 0.3 으로 고정해 확인)
    qq = rng.beta(0.3 * nu, 0.7 * nu, 400_000); a1 = rng.random(400_000) < qq; a2 = rng.random(400_000) < qq
    rho_mc = float(np.corrcoef(a1, a2)[0, 1])

    base = rows[0]
    L = []; o = L.append
    o("# 패널 내 공통 충격을 넣은 재현 실패율 — 의존 시나리오 (§28-3)")
    o(""); o(f"생성: `30_분석/패널_의존시나리오.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 경계는 선형계획(난수 없음), 검산만 몬테카를로(시드 {SEED}). ρ 격자는 결과 전 고정.")
    o(""); o("## 0. 결론")
    up = [x for x in rows if x["rho"] > 0]
    lo_dir = "올라간다" if all(x["R_3"][0] > base["R_3"][0] for x in up) else "내려간다" if all(x["R_3"][0] < base["R_3"][0] for x in up) else "일정하지 않다"
    hi_dir = "올라간다" if all(x["R_3"][1] > base["R_3"][1] for x in up) else "내려간다" if all(x["R_3"][1] < base["R_3"][1] for x in up) else "일정하지 않다"
    o(f"- 자료: L3 {n:,}라운드, 갈림 비율 S = {100*S:.2f}%. ρ = 0 (기존 가정)에서 R_3 범위 {100*base['R_3'][0]:.2f} ~ {100*base['R_3'][1]:.2f}%, 베타 조건부 {100*base['R_3_beta']:.2f}% — `패널_부분식별.md` 와 일치해야 한다(검산).")
    o(f"- 패널 내 상관 ρ 가 커지면 R_3 의 하한은 **{lo_dir}**, 상한은 **{hi_dir}**. " + " / ".join(f"ρ = {x['rho']:.2f}: {100*x['R_3'][0]:.1f} ~ {100*x['R_3'][1]:.1f}%" for x in rows) + ".")
    o(f"- 베타 G 조건부 값: " + " / ".join(f"ρ = {x['rho']:.2f}: {100*x['R_3_beta']:.1f}%" for x in rows) + ".")
    claim_ok = lo_dir == "내려간다" or hi_dir == "내려간다"
    o("- 3회차 보고 5-3 의 \"양의 의존이 있으면 하한 쪽으로 쏠린다\"는 서술은 이 모형에서 " + ("성립한다." if claim_ok else "**성립하지 않는다(반대 방향)**. 패널 안 심판끼리 양의 상관이 있으면 같은 p 에서 갈림이 덜 나오므로, 관측된 갈림 비율을 맞추려면 라운드가 **더 모호해야**(E[3p(1−p)] = S/(1−ρ) 로 커짐) 하고, 새 패널은 충격을 공유하지 않으므로 재현 실패율은 커진다. 정정 대상."))
    o("- ρ 는 이 자료로 식별되지 않는다. 표는 'ρ 가 이 값이라면'의 시나리오다.")
    o("- 위 방향은 이 공통 충격 모형족 안에서의 결과다. 패널 내 의존을 자유롭게 허용하면 같은 갈림 비율로 R_3 가 0% 까지도 내려갈 수 있다(`부분식별_보완.md` 3절, 2026-12-07 추가).")
    o(""); o("## 1. 범위 (선형계획) — 목표량별")
    o(""); o("| ρ | 독립이었다면의 갈림 비율 S/(1−ρ) | R_3 범위 | R_5 범위 | R_7 범위 |"); o("|---:|---:|---|---|---|")
    for x in rows:
        o(f"| {x['rho']:.2f} | {100*x['S_eff']:.1f}% | **{100*x['R_3'][0]:.2f} ~ {100*x['R_3'][1]:.2f}%** | {100*x['R_5'][0]:.2f} ~ {100*x['R_5'][1]:.2f}% | {100*x['R_7'][0]:.2f} ~ {100*x['R_7'][1]:.2f}% |")
    o(""); o("## 2. 베타 G 조건부 값")
    o(""); o("| ρ | α (S 를 맞추는 값) | R_3 | R_5 | R_7 | 제약 재현 (구적) |"); o("|---:|---:|---:|---:|---:|---:|")
    for x in rows:
        o(f"| {x['rho']:.2f} | {x['alpha']:.3f} | {100*x['R_3_beta']:.2f}% | {100*x['R_5_beta']:.2f}% | {100*x['R_7_beta']:.2f}% | {100*x['S_check']:.2f}% |")
    o(""); o("## 3. 극값을 주는 분포 (R_3)")
    o(""); o("| ρ | 하한을 주는 G (p: 가중) | 상한을 주는 G |"); o("|---:|---|---|")
    fs = lambda sup: ", ".join(f"{p_:.3f}: {w_:.3f}" for p_, w_ in sup)
    for x in rows:
        o(f"| {x['rho']:.2f} | {fs(x['R_3_sup'][0])} | {fs(x['R_3_sup'][1])} |")
    o(""); o("## 4. 몬테카를로 검산")
    o(""); o(f"ρ = {MC_RHO}, 베타 G(α = {rr['alpha']:.3f}), {MC_N:,} 라운드 × 패널 2개 직접 생성:")
    o(""); o("| 양 | 식 | 시뮬레이션 |"); o("|---|---:|---:|")
    o(f"| 갈림 비율 S | {100*S:.2f}% | {100*S_mc:.2f}% |")
    o(f"| R_3 | {100*rr['R_3_beta']:.2f}% | {100*R_mc:.2f}% |")
    o(f"| 같은 패널 두 심판 표의 상관 (p = 0.3 고정) | {MC_RHO:.3f} | {rho_mc:.3f} |")
    o(""); o("## 5. 읽는 법과 한계")
    o(""); o("- '공통 충격'은 패널에 속한 심판만 공유하는 것(같은 경기장·같은 각도·관중 소음·서로의 반응)을 뜻한다. 라운드 자체의 성질(누가 봐도 접전)은 충격이 아니라 p 에 들어 있다.")
    o("- 어떤 의존이 패널 간에도 공유된다면(중계 화면·해설 등 모든 평가자가 같이 보는 것) 그것은 p 의 일부라 ρ = 0 모형의 범위에 이미 포함된다.")
    o("- 쌍 일치율 과산포 검정(p = 0.024)은 쌍 사이의 이질성을 본 것이지 이 ρ 를 추정한 것이 아니다. 따라서 어느 행이 현실인지는 말할 수 없다.")
    o("- 5·7인 패널은 새 패널에도 같은 ρ 의 충격이 걸린다고 가정했다.")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
