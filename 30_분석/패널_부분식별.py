"""
패널_부분식별.py — 3인 패널의 갈림 비율 하나가 제약하는 '패널 재현 실패율'의 상·하한 (교수님 2차 피드백 2번, §24)

모형 (조건부 독립 잠재성향 모형)
    라운드 r 에 잠재 성향 p_r ∈ [0,1] (한 심판이 선수 A 를 고를 확률). 라벨을 무작위로 붙이므로 p 의 분포 G 는 0.5 대칭.
    p_r 이 주어지면 심판들은 서로 독립으로 투표한다 (= 심판 간 오류 상관 0 가정 — 이 가정 자체는 3표로 검정 불가).
관측량
    3인 패널이 2-1 로 갈릴 확률  S = E_G[ 3 p (1-p) ]                     ← 자료에서 22.1% (L3 8,972 라운드)
목표량 (G 에 따라 달라짐 — 미식별)
    m_k(p) = P(k 인 패널 다수결이 A)  (k = 3, 5, 7)
    R_3  = E_G[ 2 m_3 (1 - m_3) ]              독립 3인 패널 둘의 승자 불일치 (교수님 정의)
                                               = 관측 패널 vs 새 3인 패널의 불일치 (9/16 §E 정의를 G 로 평균한 것과 동일)
    R_5  = E_G[ m_3 (1 - m_5) + (1 - m_3) m_5 ]  관측 3인 vs 새 5인 패널 불일치
    R_7  = 같은 식, k = 7
부분식별
    S 하나만 제약하므로 R_k 의 상·하한은  min/max_G E_G[f(p)]  s.t.  E_G[3p(1-p)] = S, G 확률분포.
    격자 p ∈ {0, 0.005, ..., 1} 위 선형계획으로 정확히 푼다 (제약이 1개라 극값은 두 점 분포에서 나온다).
    난수 없음. 전부 결정적.

    python 30_분석/패널_부분식별.py --data 20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --report 10_일자별/2026-10-18/패널_부분식별.md
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmadata as md  # noqa: E402


def maj(p, k):
    """k 인 패널(홀수) 다수결이 A 일 확률."""
    need = k // 2 + 1
    return sum(stats.binom.pmf(j, k, p) for j in range(need, k + 1))


def targets(p):
    m3, m5, m7 = maj(p, 3), maj(p, 5), maj(p, 7)
    return {"R_3": 2 * m3 * (1 - m3), "R_5": m3 * (1 - m5) + (1 - m3) * m5, "R_7": m3 * (1 - m7) + (1 - m3) * m7}


def lp_bound(grid, f, g, S, sense):
    c = f if sense == "min" else -f
    res = optimize.linprog(c, A_eq=np.vstack([g, np.ones_like(g)]), b_eq=[S, 1.0], bounds=[(0, None)] * len(grid), method="highs")
    assert res.success, res.message
    w = res.x
    support = [(float(grid[i]), float(w[i])) for i in np.where(w > 1e-9)[0]]
    return (res.fun if sense == "min" else -res.fun), support


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    raw = md.load(a.data)
    L3 = md.subset(raw, "L1", "L2", "L3")
    g = L3.groupby("round_key")["diff_raw"].agg(lambda s: len(set(np.sign(s).astype(int))) > 1)
    S = float(g.mean()); n = len(g)

    grid = np.linspace(0, 1, 201)
    gS = 3 * grid * (1 - grid)
    F = {k: np.array([targets(p)[k] for p in grid]) for k in ("R_3", "R_5", "R_7")}
    bounds = {}
    for k in F:
        lo, slo = lp_bound(grid, F[k], gS, S, "min")
        hi, shi = lp_bound(grid, F[k], gS, S, "max")
        bounds[k] = (lo, slo, hi, shi)

    # 조건부 추정치: 베타(α,α) 적합 — 모멘트로 정확히 계산 (α<1 이면 밀도가 양끝에서 발산해 격자 적분이 틀린다)
    from numpy.polynomial import polynomial as Pn
    from math import comb
    def maj_poly(k):
        need = k // 2 + 1; c = np.zeros(k + 1)
        for j in range(need, k + 1):
            term = Pn.polymul(np.array([comb(k, j)]), Pn.polypow([0, 1], j)); term = Pn.polymul(term, Pn.polypow([1, -1], k - j))
            c = Pn.polyadd(c, term)
        return c
    def beta_E(poly, al):
        mom = [1.0]
        for j in range(len(poly) - 1):
            mom.append(mom[-1] * (al + j) / (2 * al + j))
        return float(np.sum(poly * np.array(mom)))
    m3p, m5p, m7p = maj_poly(3), maj_poly(5), maj_poly(7); one = np.array([1.0])
    polys = {"R_3": Pn.polysub(2 * m3p, 2 * Pn.polymul(m3p, m3p)),
             "R_5": Pn.polyadd(Pn.polymul(m3p, Pn.polysub(one, m5p)), Pn.polymul(Pn.polysub(one, m3p), m5p)),
             "R_7": Pn.polyadd(Pn.polymul(m3p, Pn.polysub(one, m7p)), Pn.polymul(Pn.polysub(one, m3p), m7p))}
    S_poly = np.array([0.0, 3.0, -3.0])
    al = optimize.brentq(lambda x: beta_E(S_poly, x) - S, 1e-3, 50)
    al_916 = 0.398   # 9/16 §E 가 쓴 값 — 역산식 오류 (아래 참조)
    def E_beta(k, a_):
        return beta_E(polys[k], a_)
    cond = {f"베타(α,α) 적합, α = {al:.3f} (S 를 정확히 맞춤)": {k: E_beta(k, al) for k in F},
            f"베타(α,α), α = {al_916} (9/16 §E 가 쓴 값 — 역산식 오류, S = {beta_E(S_poly, al_916):.3f} 에 해당)": {k: E_beta(k, al_916) for k in F}}
    # 교수님 반례 1: 두 점 분포 p0 / 1-p0 with 3p0(1-p0)=S
    p0 = (1 - np.sqrt(1 - 4 * S / 3)) / 2
    cond[f"두 점 분포 p = {p0:.4f} / {1 - p0:.4f} (교수님 반례 1)"] = targets(p0)
    # 교수님 반례 2: 비율 w 는 동전(p=0.5), 나머지는 완전 명확(p=0 또는 1)
    w = S / 0.75
    t5 = targets(0.5)
    cond[f"동전 라운드 {100 * w:.2f}% + 완전 명확 {100 * (1 - w):.2f}% (교수님 반례 2)"] = {k: w * t5[k] for k in t5}

    L = []; o = L.append
    o("# 패널 재현 실패율의 부분식별 — 갈림 비율 하나가 허용하는 범위")
    o(""); o(f"생성: `30_분석/패널_부분식별.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 난수 없음(선형계획, 결정적).")
    o("")
    o("## 1. 모형과 가정 (전부 명시)")
    o("")
    o("- 라운드 r 마다 잠재 성향 p_r (한 심판이 A 를 고를 확률). 무작위 라벨이므로 p 의 분포 G 는 0.5 대칭.")
    o("- **조건부 독립**: p_r 이 주어지면 심판들은 독립으로 투표한다. 즉 심판 간 오류 상관 = 0. 이 가정은 3표로 검정할 수 없다. 이 가정을 풀면 범위는 의존의 모양에 따라 위로도 아래로도 움직인다 — 공통 충격 모형에서는 위로(`패널_의존시나리오.md`), 패널 내 의존을 자유롭게 허용하면 0~50% 까지(`부분식별_보완.md` 3절). 가정 전체(A1~A4)는 `부분식별_보완.md` 1절.")
    o("- 라운드 간 독립, 10-8 폭 무시(승자 방향만), 채점 이진.")
    o("- 관측량: S = P(3인 패널 2-1 갈림) = E_G[3p(1−p)]. 자료: **S = {:.4f}** (L3 {:,}라운드, 갈림 {:,}).".format(S, n, int(g.sum())))
    o("")
    o("## 2. 목표량의 정의")
    o("")
    o("- m_k(p) = P(k인 패널 다수결이 A | p) = Σ_{j≥⌈k/2⌉} C(k,j) p^j (1−p)^(k−j)")
    o("- **R_3** = E_G[2·m_3(1−m_3)] — 같은 라운드를 독립적으로 본 두 3인 패널의 승자 불일치 확률 (교수님 정의). 9/16 §E 의 '관측 패널 vs 새 3인 패널'을 G 로 평균한 값과 같다(관측 패널도 G 에서 나온 독립 표본이므로).")
    o("- **R_5** = E_G[m_3(1−m_5) + (1−m_3)m_5] — 관측 3인 패널 vs 새 5인 패널. R_7 도 같은 식.")
    o("- '5인제 효과' = R_3 − R_5 가 아니라, 5인 패널이 3인 패널과 다른 결론을 낼 확률 자체를 본다. 어느 쪽이 '맞는지'는 참값이 없어 말할 수 없다.")
    o("")
    o("## 3. 부분식별 경계 — S 하나만 제약할 때 가능한 범위")
    o("")
    o("| 목표량 | 하한 | 하한을 주는 G (p: 가중) | 상한 | 상한을 주는 G |")
    o("|---|---:|---|---:|---|")
    for k, (lo, slo, hi, shi) in bounds.items():
        fs = lambda sup: ", ".join(f"{p:.3f}: {w:.3f}" for p, w in sup)
        o(f"| {k} | **{100 * lo:.2f}%** | {fs(slo)} | **{100 * hi:.2f}%** | {fs(shi)} |")
    o("")
    o("읽는 법: 갈림 비율 22.1% 와 조건부 독립만 가정하면, 3인 패널 재현 실패율은 **{:.1f}% 에서 {:.1f}% 사이 어디든** 될 수 있다. 자료가 그 안의 어디인지를 말해 주지 않는다. 이것이 미식별의 크기다.".format(100 * bounds["R_3"][0], 100 * bounds["R_3"][2]))
    o("")
    o("## 4. 조건부 추정치 — 특정 G 를 가정했을 때 (경계 안의 점들)")
    o("")
    o("| 가정한 G | R_3 | R_5 | R_7 |")
    o("|---|---:|---:|---:|")
    for name, t in cond.items():
        o(f"| {name} | {100 * t['R_3']:.2f}% | {100 * t['R_5']:.2f}% | {100 * t['R_7']:.2f}% |")
    o("")
    o(f"- 베타 적합: α = {al:.3f} 이 S 를 맞추는 유일한 값이다. **9/16 §E 는 α = 0.398 을 썼는데, 만장일치율 u = (α+2)/(2(2α+1)) 의 역산식을 α = (2u−2)/(2−4u) 로 잘못 적었다(맞는 식은 분모 1−4u).** 그 α 는 갈림 비율 33%에 해당하는 분포라, 9/16 의 라운드 12.2% / 경기 12.8% 와 E-2 민감도는 잘못된 모수 위의 값이다. 베타 조건부 값은 위 표의 α = {al:.3f} 행으로 교체한다. 교수님 7번(수작업 확인)이 요구한 바로 그 종류의 오류다.")
    o("- 교수님 반례 두 개는 각각 하한·상한 **근처**에 있다. 즉 9/16 에 보고한 3.6~12.2% 는 '선택한 분포 세 개'의 조건부 값이었고, 자료가 허용하는 범위는 그보다 넓다. 보고서에는 위 경계를 먼저 쓰고, 베타 값은 '가정 하 조건부 추정치'로만 적는다.")
    o("")
    o("## 5. 무엇이 경계를 좁히는가 (추가 관측량 → 모수 제약)")
    o("")
    o("- 4인 이상 패널 자료가 있으면 E[p²(1−p)²] 같은 고차 모멘트가 관측돼 경계가 좁아진다. UFC 자료에는 없다.")
    o("- 같은 패널이 한 경기 3라운드를 본다는 반복 구조는 **라운드 간** p 의 상관을 알려주지, 심판 간 의존을 알려주지 않는다.")
    o("- 외부 평가자(매체·팬)의 판정은 '심판과 같은 p 를 보는 독립 평가자'라는 연결 가정이 있어야만 제약이 된다(교수님 지적). 그 가정 없이 숫자만 넣으면 식별력이 생기지 않는다. 따라서 §22-3 (다) 는 '연결 가정을 명시한 시나리오'로만 쓴다.")
    o("- 심판 쌍별 일치율의 초과 분산(이항 가정 대비)은 조건부 독립 가정의 **검정**에 쓸 수 있다 — §24-4 C 후보.")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
