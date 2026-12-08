#!/usr/bin/env python3
"""2026-09-16 재검토 세션 — 기존 결과를 다른 각도에서 다시 계산한다.

무엇을 하나
    A. 점수 구조 기술통계 — 라운드별 투표 패턴(3-0 / 2-1), 10-8 비율
    B. 라벨 규약과 분산성분 — REML 없이 적률법으로 σ²_잔차·σ²_부품을 재계산해
       "σ²_잔차 0.31 = 갈린 라운드 22%의 재표현"임을 보인다
    C. 팬 앵커 대신 객관지표(유효타 차)로 난이도를 나눠 소수의견률 28배 차이를 재검증
    D. 팬 스코어카드의 사후 앵커링 — 팬 기울기가 승자 쪽으로 얼마나 쏠리는가
    E. 베타-이항 잠재 성향 모형으로 Phase 4 헤드라인(뒤집힘 확률)의 첫 추정
       — 대리 참값 없이 정의되는 "패널 재현 실패율"
    F. 심판 담당 집중도, 라운드 수(3/5) 구성

사용법
    python 30_분석/재검토_2026-09-16.py \
        --data 20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --panel 30_분석/출력/panel_judge_round.csv \
        --report 10_일자별/2026-09-16/재검토_수치.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmadata as md  # noqa: E402

L: list[str] = []


def out(t: str = "") -> None:
    print(t)
    L.append(t)


def mom_vc(d: pd.DataFrame) -> dict:
    """일원배치 적률법 분산성분 (라운드=집단). 심판 주효과가 0에 가까울 때 REML과 거의 같다."""
    g = d.groupby("round_key")["d"]
    n_i = g.size()
    within = g.var(ddof=1)
    ss_w = (within * (n_i - 1)).sum()
    df_w = (n_i - 1).sum()
    s2_e = ss_w / df_w
    grand = d["d"].mean()
    ss_b = (n_i * (g.mean() - grand) ** 2).sum()
    k = len(n_i)
    ms_b = ss_b / (k - 1)
    n0 = (n_i.sum() - (n_i ** 2).sum() / n_i.sum()) / (k - 1)
    s2_r = max((ms_b - s2_e) / n0, 0.0)
    return {"σ²_잔차": s2_e, "σ²_부품": s2_r,
            "%GRR": 100 * np.sqrt(s2_e / (s2_e + s2_r))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--panel", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20260916)
    ap.add_argument("--nsim", type=int, default=200)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    raw = md.load(a.data)
    fan = md.load_fan(a.data)
    out("# 재검토 수치 (2026-09-16) — 스크립트 `30_분석/재검토_2026-09-16.py`")
    out()

    # ── A. 점수 구조 ──
    out("## A. 점수 구조")
    out()
    L3 = md.subset(raw, "L1", "L2", "L3")
    mag = L3["diff_raw"].abs().value_counts(normalize=True).sort_index()
    out("| |점수차| | 비율 |")
    out("|---|---:|")
    for k, v in mag.items():
        out(f"| {k} | {100 * v:.2f}% |")
    # 라운드별 승자 쪽 투표 수 (as_is: a=승자)
    votes = (L3["diff_raw"] > 0).groupby(L3["round_key"]).sum()
    vc = votes.value_counts().sort_index()
    out()
    out("라운드별 '경기 승자 쪽'을 준 심판 수 (3인 완비 8,972 라운드):")
    out()
    out("| 승자 쪽 표 | 라운드 | 비율 |")
    out("|---|---:|---:|")
    for k, v in vc.items():
        out(f"| {k} | {v:,} | {100 * v / len(votes):.1f}% |")
    split = float((votes.isin([1, 2])).mean())
    out()
    out(f"- 갈린 라운드(2-1) 비율 **{100 * split:.1f}%**, 전원일치 {100 * (1 - split):.1f}%")
    out(f"- 승자 쪽 0표 라운드(패자가 만장일치로 가져간 라운드) {vc.get(0, 0):,}개 — "
        "경기 승자가 라운드를 진 경우. 정상이다")
    out()

    # ── B. 라벨 규약과 분산성분 (적률법) ──
    out("## B. 라벨 규약별 분산성분 — 적률법 재계산 (REML 없이)")
    out()
    base = md.subset(raw, "L1")
    out("| 규약 | σ²_부품 | σ²_잔차 | %GRR |")
    out("|---|---:|---:|---:|")
    res = {}
    for how in ("as_is", "random", "abs"):
        r = mom_vc(md.orient(base, how=how))
        res[how] = r
        out(f"| `{how}` | {r['σ²_부품']:.4f} | {r['σ²_잔차']:.4f} | {r['%GRR']:.1f}% |")
    out()
    # 갈린 라운드 하나의 라운드 내 분산 = (2-1, 모두 ±1이면) 4/3
    within_split = L3.groupby("round_key")["diff_raw"].var(ddof=1)
    out(f"- 라운드 내 분산(ddof=1)의 평균: 전원일치 라운드 "
        f"{within_split[votes.isin([0, 3])].mean():.3f}, 갈린 라운드 "
        f"{within_split[votes.isin([1, 2])].mean():.3f} (±1만 있으면 정확히 1.333)")
    out(f"- 따라서 σ²_잔차 ≈ P(갈림) × 1.33 + 10-8 기여 = {split:.3f} × 1.333 = "
        f"{split * 1.333:.3f} (+α) → 실측 {res['random']['σ²_잔차']:.3f}")
    out("- **σ²_잔차는 새 정보가 아니라 갈린 라운드 비율 22%의 재표현이다.**")
    out()
    # 무작위 라벨의 σ²_부품 해석
    rm = md.orient(base, how="random")
    rmean = rm.groupby("round_key")["d"].mean()
    out(f"- 무작위 라벨의 라운드 평균 d: 평균 {rmean.mean():+.3f}, E[d̄²] = {(rmean ** 2).mean():.3f}. "
        "부호가 동전 던지기이므로 σ²_부품은 '라운드가 서로 다른 정도'가 아니라 "
        "**|라운드 평균 점수차|²의 기대값**이다. 라운드가 전부 10-9 만장일치여도 σ²_부품 ≈ 1이 나온다")
    out("- 즉 %GRR의 분모는 채점 척도(10-9 위주)가 결정하고, 심판 시스템이 좋아져도 "
        "분모는 안 움직인다. **%GRR은 이 문제에서 '부품 변동 대비 비율'로서의 의미가 약하다.**")
    out()

    # ── C. 객관지표 난이도 vs 팬 난이도 ──
    out("## C. 난이도 3분위 — 팬 앵커 대신 객관지표로")
    out()
    if a.panel and a.panel.exists():
        pan = pd.read_csv(a.panel)
        pan["sig_diff"] = pan["significant_strikes_landed_a"] - pan["significant_strikes_landed_b"]
        pan["sig_tot"] = pan["significant_strikes_landed_a"] + pan["significant_strikes_landed_b"]
        pan["round_key"] = pan["decision_id"].astype(str) + "_R" + pan["round"].astype(str)
        rk = pan.drop_duplicates("round_key")[["round_key", "sig_diff", "sig_tot"]]
        d3 = L3.merge(rk, on="round_key", how="inner")
        # 소수의견 플래그
        w = np.sign(d3["diff_raw"])
        g = d3.assign(_w=w).groupby("round_key")["_w"]
        others = g.transform("sum") - w
        d3["minority"] = ((others.abs() == 2) & (np.sign(others) != w)).astype(float)
        d3["closeness"] = d3["sig_diff"].abs() / d3["sig_tot"].replace(0, np.nan)
        rounds = d3.drop_duplicates("round_key")
        q = rounds["closeness"].quantile([1 / 3, 2 / 3]).values
        def tier(x):
            if np.isnan(x):
                return "결측"
            return "접전(유효타 차 작음)" if x <= q[0] else ("중간" if x <= q[1] else "일방적(차 큼)")
        d3["tier"] = d3["closeness"].map(tier)
        out("객관지표 난이도 = |유효타 차| / 유효타 합 (심판 결과와 무관한 축). 3분위로 나눔.")
        out()
        out("| 난이도 (객관지표) | 라운드 | 심판 소수의견률 | 갈린 라운드 비율 |")
        out("|---|---:|---:|---:|")
        for t in ["일방적(차 큼)", "중간", "접전(유효타 차 작음)"]:
            s = d3[d3.tier == t]
            nr = s.round_key.nunique()
            sp = s.groupby("round_key")["minority"].max().mean()
            out(f"| {t} | {nr:,} | {100 * s.minority.mean():.1f}% | {100 * sp:.1f}% |")
        ratio_obj = (d3[d3.tier == "접전(유효타 차 작음)"].minority.mean()
                     / d3[d3.tier == "일방적(차 큼)"].minority.mean())
        out()
        out(f"- 객관지표 기준 접전/일방적 소수의견률 비 = **{ratio_obj:.1f}배** "
            "(팬 앵커 기준은 28배)")
        # 팬 기준 재현
        wf, info = md.attach_fan(raw, fan)
        wf3 = wf[wf.round_key.isin(L3.round_key)].copy()
        w2 = np.sign(wf3["diff_raw"])
        g2 = wf3.assign(_w=w2).groupby("round_key")["_w"]
        o2 = g2.transform("sum") - w2
        wf3["minority"] = ((o2.abs() == 2) & (np.sign(o2) != w2)).astype(float)
        wf3["fan_close"] = (wf3["fan_lean"] - 0.5).abs()
        r2 = wf3.drop_duplicates("round_key")
        qf = r2["fan_close"].quantile([1 / 3, 2 / 3]).values
        wf3["ftier"] = pd.cut(wf3["fan_close"], [-1, qf[0], qf[1], 1],
                              labels=["접전(팬)", "중간(팬)", "일방적(팬)"])
        fr = wf3.groupby("ftier", observed=True)["minority"].mean()
        out(f"- 팬 기준 재현: 일방적 {100 * fr['일방적(팬)']:.1f}% / 중간 {100 * fr['중간(팬)']:.1f}% "
            f"/ 접전 {100 * fr['접전(팬)']:.1f}% → {fr['접전(팬)'] / max(fr['일방적(팬)'], 1e-9):.0f}배")
        # 두 난이도 축의 상관
        both = wf3.drop_duplicates("round_key").merge(rk, on="round_key")
        both["closeness"] = both["sig_diff"].abs() / both["sig_tot"].replace(0, np.nan)
        rho = stats.spearmanr(both["fan_close"], both["closeness"], nan_policy="omit").statistic
        out(f"- 팬 난이도와 객관지표 난이도의 순위상관 ρ = {rho:.3f} (라운드 {len(both):,})")
        out("- **해석**: 난이도가 불일치를 좌우한다는 방향은 객관지표로도 유지된다. "
            "다만 배율은 팬 앵커가 크게 부풀린다 — 팬은 결과를 알고 채점하므로 "
            "'팬이 갈린 라운드'와 '심판이 갈린 라운드'가 같은 사건을 두 번 세는 성격이 있다.")
        out()
    else:
        out("(패널 파일 없음 — 건너뜀)")
        out()

    # ── D. 팬 사후 앵커링 ──
    out("## D. 팬 스코어카드의 사후 앵커링")
    out()
    wf, info = md.attach_fan(raw, fan)
    r1 = wf.drop_duplicates("round_key")
    out(f"- 팬 기울기(승자 쪽 비율) 중앙값 {r1.fan_lean.median():.3f}, "
        f"승자 쪽 ≥ 0.5 인 라운드 {100 * (r1.fan_lean >= 0.5).mean():.1f}%")
    # 갈린 라운드에서 팬은 다수 심판 쪽으로 얼마나 가나
    votes_all = (wf["diff_raw"] > 0).groupby(wf["round_key"]).sum()
    n_all = wf.groupby("round_key")["diff_raw"].size()
    r1 = r1.set_index("round_key")
    r1["v"] = votes_all
    r1["n"] = n_all
    sp = r1[(r1.n == 3) & r1.v.isin([1, 2])]
    maj_side_lean = np.where(sp.v == 2, sp.fan_lean, 1 - sp.fan_lean)
    out(f"- 갈린 라운드 {len(sp):,}개에서 팬이 **심판 다수 쪽**을 준 비율 평균 "
        f"{100 * np.nanmean(maj_side_lean):.1f}% (독립이면 50% 근처, 라운드 난이도 반영해도 "
        "— 다만 라운드가 진짜 접전이어서 팬도 다수 쪽으로 기울었을 가능성과 구분되지 않는다. "
        "**이 수치로 앵커링을 입증할 수는 없다.** 확실한 것은 설계상 팬이 공식 결과를 본 뒤 제출한다는 사실뿐이다)")
    dec = pd.concat([pd.read_csv(d / "decisions.csv") for d in a.data]).drop_duplicates("decision_id")
    fs = dec["fan_scorecards"].dropna()
    out(f"- 경기당 팬 스코어카드 제출 수: 중앙값 {fs.median():.0f}, 하위 10% {fs.quantile(0.1):.0f}, "
        f"상위 10% {fs.quantile(0.9):.0f}. 10건 미만 경기 {100 * (fs < 10).mean():.1f}%")
    out("- 제출 수가 적은 경기의 팬 기울기는 소수 의견에 좌우된다. 라쉬 앵커·난이도 분위에 그대로 쓰면 잡음이 들어간다")
    out()

    # ── E. 베타-이항 잠재 성향 모형 → 뒤집힘 확률 ──
    out("## E. 대리 참값 없이 정의되는 뒤집힘 확률 — 베타-이항 잠재성향 모형 (1차 추정)")
    out()
    out("모형: 라운드 r마다 잠재 성향 p_r ~ Beta(α, α) (무작위 라벨이라 0.5 대칭). "
        "심판은 p_r로 독립 베르누이 투표. 3인 라운드의 (3-0 / 2-1) 비율 하나로 α가 식별된다.")
    out()
    # P(만장일치) = (α+2) / (2(2α+1))
    p_unan = 1 - split
    alpha = (2 * p_unan - 2) / (2 - 4 * p_unan)  # solve (α+2)/(2(2α+1)) = p_unan
    out(f"- 관측 만장일치율 {100 * p_unan:.1f}% → **α = {alpha:.3f}** (α<1: U자형 — 대부분 라운드는 명확, "
        "일부는 동전 던지기)")
    # 분포 요약
    ps = stats.beta(alpha, alpha)
    out(f"- 함의: 잠재 성향이 0.4~0.6(진짜 접전)인 라운드 비율 {100 * (ps.cdf(0.6) - ps.cdf(0.4)):.1f}%, "
        f"0.1 미만/0.9 초과(명확) {100 * (ps.cdf(0.1) + 1 - ps.cdf(0.9)):.1f}%")
    out()
    # 라운드 수준: 새 n인 패널의 다수결이 원 3인 패널 다수결과 다를 확률 (사후분포 사용)
    def round_flip(n_new: int, k_obs: int, n_obs: int = 3, m: int = 4000) -> float:
        post = stats.beta(alpha + k_obs, alpha + n_obs - k_obs)
        p = post.rvs(m, random_state=rng)
        kn = rng.binomial(n_new, p)
        maj_obs = k_obs * 2 > n_obs
        return float(((kn * 2 > n_new) != maj_obs).mean())
    out("라운드 수준 — 같은 라운드를 다른 n인 패널이 봤을 때 다수결이 바뀔 확률 (사후예측):")
    out()
    out("| 관측 패턴 | 라운드 비율 | 새 3인 패널 | 새 5인 패널 | 새 7인 패널 |")
    out("|---|---:|---:|---:|---:|")
    tot_r = {3: 0.0, 5: 0.0, 7: 0.0}
    for k_obs, lab in [(3, "3-0"), (2, "2-1")]:
        share = split if k_obs == 2 else 1 - split
        row = []
        for n_new in (3, 5, 7):
            f = round_flip(n_new, k_obs)
            tot_r[n_new] += share * f
            row.append(f)
        out(f"| {lab} | {100 * share:.1f}% | {100 * row[0]:.1f}% | {100 * row[1]:.1f}% | {100 * row[2]:.1f}% |")
    out(f"| **전체 가중** | 100% | **{100 * tot_r[3]:.1f}%** | **{100 * tot_r[5]:.1f}%** | **{100 * tot_r[7]:.1f}%** |")
    out()
    # 경기 수준: 각 라운드 p_r 사후에서 뽑아 n인 패널이 각자 라운드 합산 → 다수결 승자
    out("경기 수준 — 라운드 합산 후 심판 다수결로 승자 결정. 새 패널 승자 ≠ 관측 승자 확률:")
    out()
    fights = L3.groupby("fight_id")
    rows = []
    for fid, f in fights:
        rk_votes = (f["diff_raw"] > 0).groupby(f["round_key"]).sum().values
        rows.append((fid, rk_votes))
    def fight_flip(n_new: int, nsim: int) -> tuple[float, float]:
        flips = []
        for fid, kv in rows:
            k = np.asarray(kv)
            nr = len(k)
            p = stats.beta(alpha + k, alpha + 3 - k).rvs((nsim, nr), random_state=rng)  # (sim, round)
            # 각 심판 j: 라운드별로 승자 쪽에 투표하면 +1 아니면 -1 → 합산
            v = rng.random((nsim, n_new, nr)) < p[:, None, :]
            tot = (2 * v - 1).sum(axis=2)  # (sim, judge) 승자 기준 점수차 합
            # 심판 카드: >0 승자, <0 패자, =0 무승부 카드
            card = np.sign(tot)
            win_votes = (card > 0).sum(axis=1)
            lose_votes = (card < 0).sum(axis=1)
            new_winner_is_obs = win_votes > lose_votes
            draw_or_maj = (win_votes == lose_votes)
            flips.append(((~new_winner_is_obs) & ~draw_or_maj).mean() + 0.5 * draw_or_maj.mean())
        flips = np.array(flips)
        return float(flips.mean()), float(np.median(flips))
    out("| 새 패널 인원 | 평균 뒤집힘 확률 (경기 평균) | 중앙값 |")
    out("|---|---:|---:|")
    for n_new in (3, 5, 7):
        m_, md_ = fight_flip(n_new, a.nsim)
        out(f"| {n_new}인 | **{100 * m_:.1f}%** | {100 * md_:.1f}% |")
    out()
    out("> 이 값은 '관측 패널 대비 새 패널의 재현 실패율'이다. 참값을 전제하지 않으며, "
        "MSA 용어로는 **재현성 기반 판정 불일치 확률**이다. 가정: 심판 교환가능·조건부 독립, "
        "10-8 무시(±1), 라운드 간 독립, 사후분포는 관측 3표 사용(수축). "
        "**Phase 3(대리 참값) 없이도 Phase 4의 뼈대 숫자가 정의된다는 것을 보이는 1차 추정이지 최종값이 아니다.**")
    out()

    # ── E2. 잠재 성향 분포의 형태 민감도 ──
    out("### E-2. 분포 형태에 대한 민감도 — 3표로는 형태가 식별되지 않는다")
    out()
    out("같은 만장일치율 77.9%를 내는 다른 두 분포로 5인제 효과를 다시 계산한다.")
    out()
    def flip_two_point(pi, q, n_new, n_obs=3):
        # 라운드의 비율 pi는 p=0.5(동전), 나머지는 p=q 또는 1-q (대칭). 새 n인 패널 다수결 vs 원 3인 다수결
        def pat(p, n):
            k = np.arange(n + 1); return stats.binom.pmf(k, n, p)
        tot = 0.0
        for w, p in [(pi, 0.5), ((1 - pi) / 2, q), ((1 - pi) / 2, 1 - q)]:
            po, pn = pat(p, n_obs), pat(p, n_new)
            maj_o = po[np.arange(n_obs + 1) * 2 > n_obs].sum()
            maj_n = pn[np.arange(n_new + 1) * 2 > n_new].sum()
            tot += w * (maj_o * (1 - maj_n) + (1 - maj_o) * maj_n)
        return tot
    out("| 잠재 성향 분포 (만장일치율 77.9% 유지) | 새 3인 | 새 5인 | 새 7인 |")
    out("|---|---:|---:|---:|")
    for name, pi, q in [("동전 라운드 12.9% + 나머지 p=0.05/0.95 (라운드 자체가 모호)", None, 0.05),
                        ("동전 라운드 0% + 전부 p=q (심판 잡음이 원인)", 0.0, None)]:
        if pi is None:
            un = q ** 3 + (1 - q) ** 3
            pi = (un - p_unan) / (un - 0.25)
        if q is None:
            q = optimize.brentq(lambda x: x ** 3 + (1 - x) ** 3 - p_unan, 0.5001, 0.9999)
        vals = [flip_two_point(pi, q, n) for n in (3, 5, 7)]
        out(f"| {name} (π={pi:.3f}, q={q:.3f}) | {100 * vals[0]:.1f}% | {100 * vals[1]:.1f}% | {100 * vals[2]:.1f}% |")
    out()
    out("> **같은 데이터, 같은 22%인데 5인제 효과가 '거의 없음'부터 '뚜렷함'까지 갈린다.** "
        "3인 투표만으로는 '라운드가 원래 모호한가'와 '심판이 흔들리는가'를 구분할 수 없다. "
        "이것이 Phase 4가 넘어야 할 진짜 식별 문제이고, 라운드 객관지표(Phase 3)나 "
        "추가 평가자 표(미디어 라운드별 점수)가 필요한 이유다. σ²=0.31 하나로 시뮬레이션하면 이 불확실성이 숨는다.")
    out()

    # ── F. 구조 ──
    out("## F. 구조 확인")
    out()
    jc = L3.drop_duplicates(["fight_id", "judge_id"]).groupby("judge_id").size().sort_values(ascending=False)
    out(f"- 심판 {len(jc)}명. 상위 10명이 심판 배정의 {100 * jc.head(10).sum() / jc.sum():.1f}%, "
        f"상위 30명이 {100 * jc.head(30).sum() / jc.sum():.1f}% 담당. 30경기 이상 {int((jc >= 30).sum())}명")
    nr = L3.groupby("fight_id")["round"].max()
    out(f"- 경기 라운드 수: 3R {100 * (nr == 3).mean():.1f}% / 5R {100 * (nr == 5).mean():.1f}% / 기타 {100 * (~nr.isin([3, 5])).mean():.1f}%")
    # 스플릿 판정 비율 (경기 수준)
    card = L3.groupby(["fight_id", "judge_id"])["diff_raw"].sum()
    fw = card.groupby("fight_id").apply(lambda s: ((s > 0).sum(), (s < 0).sum(), (s == 0).sum()))
    split_dec = fw.map(lambda t: t[0] == 2 and t[1] == 1).mean()
    maj_dec = fw.map(lambda t: t[0] == 2 and t[2] == 1).mean()
    out(f"- 경기 수준: 스플릿 판정 {100 * split_dec:.1f}%, 머저리티(한 명 무승부) {100 * maj_dec:.1f}%, "
        f"만장일치 {100 * fw.map(lambda t: t[0] == 3).mean():.1f}%")
    out()

    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"\n보고서 저장: {a.report}")


if __name__ == "__main__":
    main()
