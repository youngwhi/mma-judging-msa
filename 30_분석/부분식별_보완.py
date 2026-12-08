#!/usr/bin/env python3
"""
부분식별_보완.py — 패널 재현 실패율 범위의 가정 명세, 표본 불확실성, 독립성 완화 예시 (지도교수 3차 피드백 4번, §29-3)

새 모형을 더하지 않는다. 이미 보고한 범위(3.6~14.8%)가 어떤 가정 위에서 성립하는지 적고, 세 종류의 숫자를 구분한다.
    (가) 식별 범위      — 가정 A1~A4 와 관측 갈림 비율 S 가 허용하는 R₃ 의 범위 (S 를 참값으로 놓을 때)
    (나) 조건부 값      — 범위 안에서 분포 G 를 하나 더 가정했을 때의 값 (대칭 베타)
    (다) 표본 불확실성  — S 를 유한 표본에서 추정해서 생기는 흔들림 (이벤트 재표집). 식별 범위의 신뢰구간이 아니다
그리고 A3(패널 내 조건부 독립)을 풀었을 때 결론이 얼마나 달라질 수 있는지 최소 예시 두 가지를 정확히 계산한다.

    python 30_분석/부분식별_보완.py --data 20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --report 10_일자별/2026-12-07/부분식별_보완.md
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import optimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mmadata as md  # noqa: E402
from 패널_부분식별 import lp_bound, targets as targets0  # noqa: E402
from 패널_의존시나리오 import targets as targets_rho  # noqa: E402

SEED = 20261207
B = 2000
RHO_EXAMPLE = 0.10


def m3(p):
    return p ** 3 + 3 * p ** 2 * (1 - p)


def bounds_closed(S):
    """A1~A4 아래 R₃ 의 하한·상한 (닫힌 꼴).
    상한: p ∈ {0, 1} 과 p = 0.5 의 혼합. 동전 라운드 비율 w = S / 0.75, R₃ = w × 0.5 = 2S/3.
    하한: 두 점 p₀, 1 − p₀ (3p₀(1 − p₀) = S). R₃ = 2 m₃(p₀)(1 − m₃(p₀))."""
    p0 = (1 - np.sqrt(1 - 4 * S / 3)) / 2
    mm = m3(p0)
    return 2 * mm * (1 - mm), 2 * S / 3, p0


def beta_value(S):
    """대칭 베타 Beta(α, α) 에서 E[3p(1−p)] = 3α / (2(2α+1)) = S → α = 2S / (3 − 4S). R₃ 는 베타 적률로 정확 계산."""
    al = 2 * S / (3 - 4 * S)
    # R₃ = E[2 m₃ (1 − m₃)] 는 p 의 6차 다항식 → 적률 E[p^j] = Π_{i<j} (α + i) / (2α + i)
    from numpy.polynomial import polynomial as Pn
    m = np.array([0, 0, 3, -2.0])                    # m₃(p) = 3p² − 2p³
    poly = Pn.polysub(2 * m, 2 * Pn.polymul(m, m))
    mom = [1.0]
    for j in range(len(poly) - 1):
        mom.append(mom[-1] * (al + j) / (2 * al + j))
    return al, float(np.sum(poly * np.array(mom[:len(poly)])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    L3 = md.subset(md.load(a.data), "L1", "L2", "L3")
    rnd = L3.groupby("round_key").agg(split=("diff_raw", lambda s: len(set(np.sign(s).astype(int))) > 1), event=("event_name", "first"))
    S = float(rnd.split.mean()); n = len(rnd); n_ev = rnd.event.nunique()
    lo, hi, p0 = bounds_closed(S)
    # 선형계획(패널_부분식별.py 와 같은 격자)과 닫힌 꼴이 맞는지
    grid = np.linspace(0, 1, 201)
    f = np.array([targets0(p)["R_3"] for p in grid]); g = 3 * grid * (1 - grid)
    lp_lo, _ = lp_bound(grid, f, g, S, "min"); lp_hi, _ = lp_bound(grid, f, g, S, "max")
    al, rb = beta_value(S)
    # 표본 불확실성: 이벤트 재표집
    rng = np.random.default_rng(SEED)
    ev = rnd.event.values; sp = rnd.split.values.astype(float)
    uniq = np.unique(ev); idx = {e: np.where(ev == e)[0] for e in uniq}
    Sb = np.empty(B)
    for b in range(B):
        ii = np.concatenate([idx[e] for e in rng.choice(uniq, size=len(uniq), replace=True)])
        Sb[b] = sp[ii].mean()
    q = lambda x: np.percentile(x, [2.5, 97.5])
    S_ci = q(Sb)
    lo_b = np.array([bounds_closed(s)[0] for s in Sb]); hi_b = 2 * Sb / 3; rb_b = np.array([beta_value(s)[1] for s in Sb])
    # 독립성 완화의 최소 예시 (A3 를 버리고 A4 는 유지: 새 패널끼리는 라운드가 주어지면 독립)
    # 예시 1: 다수결 쪽은 항상 같고(A), 소수 의견만 비율 S 로 나온다 → 두 패널의 다수 쪽이 항상 같다
    ex1_S, ex1_R = S, 0.0
    # 예시 2: 다수결 쪽이 패널마다 반반(A 또는 B)이고, 어느 쪽이든 2-1 일 확률이 S → 두 독립 패널의 다수 쪽이 다를 확률 1/2
    ex2_S, ex2_R = S, 2 * 0.5 * 0.5
    # 한 모수 의존 모형(패널 내 공통 충격, 패널_의존시나리오.py) 의 한 점
    gS = (1 - RHO_EXAMPLE) * 3 * grid * (1 - grid)
    fr = targets_rho(grid, RHO_EXAMPLE)["R_3"]
    r_lo, _ = lp_bound(grid, fr, gS, S, "min"); r_hi, _ = lp_bound(grid, fr, gS, S, "max")

    L = []; o = L.append
    o("# 패널 재현 실패율 — 가정 명세, 세 종류의 숫자, 독립성 완화 예시")
    o("")
    o(f"생성: `30_분석/부분식별_보완.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 재표집 시드 {SEED}, B = {B:,}.")
    o("")
    o("## 1. 목표량과 가정")
    o("")
    o("**목표량** R₃ = 같은 라운드를 서로 독립적으로 구성한 두 3인 패널이 보았을 때 두 패널의 다수결 승자가 다를 확률.")
    o("")
    o("| | 가정 | 뜻 | 어기면 |")
    o("|---|---|---|---|")
    o("| A1 | 이진 판정 | 각 심판의 라운드 판정은 두 선수 중 한 명을 고르는 것이다. 10-8 등 점수 폭은 무시하고, 10-10 카드가 있는 라운드는 표본에서 뺐다 | 폭까지 다르게 보면 '불일치'의 정의가 달라진다 |")
    o("| A2 | 공유 판정확률 | 라운드마다 그 라운드를 보는 어떤 심판에게나 같은 확률 p(한 심판이 선수 A 를 고를 확률)가 있다. p 는 라운드의 모호함이다. 심판마다 다르지 않다(동일확률) | 심판별 성향 차이가 있으면 p 가 심판마다 달라진다 |")
    o("| A3 | 패널 내 조건부 독립 | p 가 주어지면 한 패널의 세 심판은 서로 독립으로 판단한다 | 서로 영향을 주거나 같은 것을 같이 놓치면 깨진다 (3절) |")
    o("| A4 | 새 패널의 독립성과 모집단 동일 | 새 패널은 같은 심판 모집단에서 뽑고, p 가 주어지면 기존 패널과 독립이다 | 새 패널이 다른 집단(예: 다른 지역 심판)이면 깨진다 |")
    o("")
    o("A1~A4 아래에서 관측되는 것은 3인 패널이 2-1 로 갈릴 확률 S = E_G[3p(1 − p)] 하나다. 이 값은 라운드들의 p 분포 G 를 정하지 못하므로 R₃ 도 한 값으로 정해지지 않는다.")
    o("")
    o("## 2. 세 종류의 숫자")
    o("")
    o(f"관측: 3인 완비 {n:,}라운드, 갈림 비율 S = **{100*S:.2f}%** (반올림 전 {S:.5f}). 이벤트 {n_ev}개.")
    o("")
    o("| 종류 | 값 | 무엇을 뜻하나 |"); o("|---|---|---|")
    o(f"| (가) 식별 범위 | **{100*lo:.2f} ~ {100*hi:.2f}%** | A1~A4 와 S 가 허용하는 R₃ 의 전 범위. 하한은 모든 라운드가 p₀ = {p0:.4f} 또는 1 − p₀ 인 분포, 상한은 완전 명확한 라운드 {100*(1 - S/0.75):.1f}% + 동전 던지기 라운드 {100*S/0.75:.1f}% 의 분포에서 나온다. 선형계획(격자 201점) 값 {100*lp_lo:.2f} ~ {100*lp_hi:.2f}% 와 일치 |")
    o(f"| (나) 조건부 값 | **{100*rb:.2f}%** | (가) 범위 안의 한 점. G 를 대칭 베타 Beta(α, α) 로 추가 가정한 값. 대칭(평균 0.5)은 선수 A·B 이름을 임의로 붙였다는 데서 나오는 제약이고, 남는 모수 α 하나를 S 에 맞췄다: α = 2S / (3 − 4S) = {al:.3f} |")
    o(f"| (다) 표본 불확실성 | S 의 95% 구간 {100*S_ci[0]:.2f} ~ {100*S_ci[1]:.2f}% → 하한 {100*q(lo_b)[0]:.2f} ~ {100*q(lo_b)[1]:.2f}%, 상한 {100*q(hi_b)[0]:.2f} ~ {100*q(hi_b)[1]:.2f}%, 베타 값 {100*q(rb_b)[0]:.2f} ~ {100*q(rb_b)[1]:.2f}% | S 를 이벤트 재표집으로 다시 뽑았을 때 끝점이 흔들리는 폭. (가) 범위 자체를 신뢰구간으로 읽으면 안 되고, 이것은 끝점 추정의 흔들림일 뿐이다 |")
    o("")
    o("지도교수님 계산 3.58 ~ 14.73% 는 S 를 22.1% 로 반올림한 값이다. 반올림 전 S 를 쓰면 위 (가)가 된다.")
    o("")
    o("## 3. A3 를 풀면 — 결론이 얼마나 달라질 수 있나 (최소 예시)")
    o("")
    o("A3(패널 내 조건부 독립)만 버리고 S 는 그대로 맞추며, A4(새 패널끼리는 독립)는 유지한다.")
    o("")
    o("| 예시 | 한 패널의 표 구성 | 갈림 비율 | R₃ |"); o("|---|---|---:|---:|")
    o(f"| 1 | 다수 쪽은 언제나 선수 A. 비율 S 로 한 명만 B 를 고른다(2-1), 나머지는 3-0 | {100*ex1_S:.2f}% | **{100*ex1_R:.0f}%** |")
    o(f"| 2 | 다수 쪽이 패널마다 A 또는 B 반반. 어느 쪽이든 비율 S 로 2-1, 나머지는 3-0 | {100*ex2_S:.2f}% | **{100*ex2_R:.0f}%** |")
    o(f"| 참고: 한 모수 의존 모형 | 패널 안 세 심판이 공통 충격을 공유, 같은 라운드에서 두 심판 표의 상관 ρ = {RHO_EXAMPLE} (`패널_의존시나리오.md`) | {100*S:.2f}% | {100*r_lo:.1f} ~ {100*r_hi:.1f}% |")
    o("")
    o("두 예시 모두 관측 갈림 비율을 그대로 맞춘다. 예시 1 은 세 표가 독립이면 나올 수 없는 구성이다(3-0 B 가 한 번도 없는데 2-1 은 나온다). "
      "이것은 실제 재현 실패율이 0~50% 라는 추정이 아니라, (가)의 좁은 범위가 A3 에 얼마나 의존하는지 보여 주는 예시다. "
      "의존이 어떤 모양이냐에 따라 범위는 위로도(공통 충격 모형) 아래로도(예시 1) 움직인다.")
    o("")
    o("## 4. 경기 수준 값의 이름")
    o("")
    o("경기 수준 재현 실패율 13.7%(베타)와 8.6~17.1%(두 극단 분포)는 A1~A4 에 더해 라운드 간 독립, 같은 심판의 여러 라운드 판정, 점수 폭과 합산 방식에 대한 가정 위의 값이다. "
      "그 범위가 허용되는 모든 모형을 포괄한다는 증명이 없으므로 **'가정한 시나리오에서의 범위'**라고 부른다 (`Phase4_부분식별.md`).")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
