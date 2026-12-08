"""
심판쌍_일치율.py — 심판 쌍별 승자 방향 일치율의 과산포 검정 (§25-2, C). 조건부 독립·교환가능 가정이 자료와 모순되는가.

영가설 H0: 심판 교환가능 + 라운드 성향 p 가 주어지면 독립 투표. 그러면 모든 쌍의 일치 확률 = E[p² + (1−p)²] = 1 − (2/3)S.
검정 통계량: D = Σ_ij n_ij (a_ij − ā)² / (ā(1−ā))   (공유 라운드 ≥ MIN 인 쌍)
기준 분포: H0 하 모수적 부트스트랩 — 라운드 성향 p_r ~ Beta(α, α) (α 는 S 를 맞추는 값), 실제 심판 배정 그대로, 독립 투표. B = 500, 시드 20261021.
해석 규칙(사전 고정): 과산포 없음 → 가정과 모순되지 않음(입증 아님). 과산포 있음 → 쌍 특이적 의존 또는 심판 이질성. 개인 지목 없음.

    python 30_분석/심판쌍_일치율.py --data 20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --report 10_일자별/2026-10-21/심판쌍_일치율.md
"""
from __future__ import annotations

import argparse
import itertools
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmadata as md  # noqa: E402

SEED = 20261021
B = 500
MIN_SHARED = 50


def pair_stats(sign_mat, judges_mat, min_shared):
    """sign_mat: (라운드, 3) 부호. judges_mat: (라운드, 3) 심판 id. 쌍별 (n, 일치 수)."""
    n = {}; agree = {}
    for k in range(sign_mat.shape[0]):
        js = judges_mat[k]; sg = sign_mat[k]
        for a_, b_ in itertools.combinations(range(3), 2):
            key = (js[a_], js[b_]) if js[a_] < js[b_] else (js[b_], js[a_])
            n[key] = n.get(key, 0) + 1
            agree[key] = agree.get(key, 0) + int(sg[a_] == sg[b_])
    keys = [k for k, v in n.items() if v >= min_shared]
    nn = np.array([n[k] for k in keys]); aa = np.array([agree[k] for k in keys])
    return keys, nn, aa


def dispersion(nn, aa):
    rate = aa / nn; abar = aa.sum() / nn.sum()
    return float(np.sum(nn * (rate - abar) ** 2) / (abar * (1 - abar))), rate, abar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    raw = md.load(a.data)
    L3 = md.subset(raw, "L1", "L2", "L3").sort_values(["round_key", "judge_id"])
    g = L3.groupby("round_key")
    sign_mat = np.vstack(g["diff_raw"].apply(lambda s: np.sign(s.values).astype(int)).values)
    judges_mat = np.vstack(g["judge_id"].apply(lambda s: s.values).values)
    R = sign_mat.shape[0]
    S = float(np.mean([len(set(r)) > 1 for r in sign_mat]))
    a_null = 1 - 2 * S / 3

    keys, nn, aa = pair_stats(sign_mat, judges_mat, MIN_SHARED)
    D_obs, rate, abar = dispersion(nn, aa)
    df_ = len(keys) - 1

    # H0 모수적 부트스트랩: p ~ Beta(α, α), 라벨 무작위이므로 부호만 중요
    al = optimize.brentq(lambda x: 3 * (0.5 - (x + 1) / (2 * (2 * x + 1))) - S, 1e-3, 50)
    rng = np.random.default_rng(SEED)
    D_null = []
    for _ in range(B):
        p = rng.beta(al, al, size=R)
        votes = (rng.random((R, 3)) < p[:, None]).astype(int) * 2 - 1
        _, nn_b, aa_b = pair_stats(votes, judges_mat, MIN_SHARED)
        D_null.append(dispersion(nn_b, aa_b)[0])
    D_null = np.array(D_null)
    p_boot = float(np.mean(D_null >= D_obs))

    # 친숙도(공유 라운드 수) vs 일치율
    rho = stats.spearmanr(nn, rate)
    # 쌍별 일치율의 분포 요약 (개인 지목 없음)
    q = np.percentile(rate, [10, 25, 50, 75, 90])
    # 비교: 같은 통계량을 "심판 이질성만" 가정으로? — 범위 밖. 대신 쌍별 z 의 분포
    z = (rate - abar) / np.sqrt(abar * (1 - abar) / nn)

    L = []; o = L.append
    o("# 심판 쌍별 일치율 — 조건부 독립·교환가능 가정의 과산포 검정 (§25-2)")
    o(""); o(f"생성: `30_분석/심판쌍_일치율.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 시드 {SEED}, 부트스트랩 B = {B}.")
    o("")
    o("## 1. 설정")
    o(""); o(f"- L3 {R:,}라운드, 갈림 비율 S = {100 * S:.2f}%. 공유 라운드 ≥ {MIN_SHARED} 인 심판 쌍 **{len(keys)}쌍** (공유 라운드 합 {nn.sum():,}).")
    o(f"- H0 하 공통 일치 확률 1 − (2/3)S = **{100 * a_null:.2f}%**. 관측 전체 일치율(쌍 가중) ā = **{100 * abar:.2f}%**.")
    o(f"- 영가설 분포 생성: p_r ~ Beta({al:.3f}, {al:.3f}), 실제 심판 배정 구조 그대로, 독립 투표.")
    o("")
    o("## 2. 과산포 검정")
    o(""); o("| 항목 | 값 |"); o("|---|---:|")
    o(f"| 관측 D | {D_obs:.1f} |"); o(f"| 자유도 (쌍 수 − 1) | {df_} |")
    o(f"| H0 부트스트랩 D: 평균 / 95% 분위 | {D_null.mean():.1f} / {np.percentile(D_null, 95):.1f} |")
    o(f"| 부트스트랩 p-값 P(D_null ≥ D_obs) | **{p_boot:.3f}** |")
    o(f"| 산포비 D_obs / 평균(D_null) | {D_obs / D_null.mean():.2f} |")
    o("")
    o(f"쌍별 일치율 분포(10/25/50/75/90 분위): {' / '.join(f'{100 * v:.1f}%' for v in q)}. 쌍별 z 의 표준편차 {z.std():.2f} (H0 ≈ 1).")
    o(f"일치율과 공유 라운드 수(친숙도)의 순위상관 ρ = {rho.statistic:+.3f} (p = {rho.pvalue:.3f}).")
    o("")
    o("## 3. 해석 (규칙은 §25-2 에 결과 전 고정)")
    o("")
    if p_boot >= 0.05:
        o(f"- 과산포가 **검출되지 않았다**(p = {p_boot:.3f}). 쌍별 일치율의 흩어짐은 라운드 성향이 Beta 이고 심판이 교환가능·조건부 독립이라는 영가설이 만드는 표집 산포 안에 있다. 이것은 가정을 **입증**하는 것이 아니라 **모순되지 않는다**는 뜻이며, 검정력은 공유 라운드 ≥ {MIN_SHARED} 인 {len(keys)}쌍에 한정된다.")
        o("- 함의: 부분식별 경계(§24-5 ②)의 조건부 독립 가정을 이 자료로 기각할 수 없다. 경계는 그대로 둔다. 쌍 특이적 의존(특정 두 심판이 유독 같이 움직임)의 증거는 없다.")
    else:
        o(f"- 과산포가 **검출됐다**(p = {p_boot:.3f}, 산포비 {D_obs / D_null.mean():.2f}). 쌍별 일치율이 영가설보다 더 흩어져 있다. 원인은 (a) 쌍 특이적 의존 (b) 심판 이질성(엄격도·기준 차이) (c) 쌍마다 보는 라운드 구성이 다름(체급·시기) 중 어느 것인지 이 검정만으로 가르지 못한다.")
        o("- 함의(2026-12-07 수정): 영가설은 실제 심판 배정 구조(어느 쌍이 몇 라운드를 같이 봤는지)를 고정하고, 라운드 판정확률을 대칭 베타에서 라운드마다 독립으로 뽑아 모든 쌍에 같은 분포를 적용했다. 쌍마다 보는 라운드의 난이도가 다를 가능성(체급·시기·지역 배정)은 반영하지 않았으므로, 이 p 를 조건부 독립 위반의 직접 증거로 보기는 어렵다. 쌍 사이에 이질성이 있다는 신호로만 쓴다. 개인 지목은 하지 않는다.")
    o(f"- 친숙도와 일치율의 상관 ρ = {rho.statistic:+.3f}: " + ("의미 있는 관계 없음." if rho.pvalue >= 0.05 else "자주 같이 앉는 쌍일수록 " + ("더" if rho.statistic > 0 else "덜") + " 일치 — 의존의 간접 신호이나 배정 구조(같은 지역·시기)와 혼동됨."))
    o("")
    o("## 4. 이 검정이 보는 것과 못 보는 것")
    o("")
    o("- 본다: '모든 쌍의 일치 확률이 같다'는 교환가능+조건부 독립의 함의. 쌍 수준의 **이질성**.")
    o("- 못 본다: 모든 쌍에 **공통으로** 걸린 의존(세 심판이 같은 각도에서 같은 것을 봄). 그런 의존은 쌍별 일치율을 모두 같이 올려 S 를 낮추므로, 갈림 비율 하나로는 p 의 분포와 구분되지 않는다. 그 크기를 가정했을 때의 범위는 `패널_의존시나리오.md` 의 시나리오 표.")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
