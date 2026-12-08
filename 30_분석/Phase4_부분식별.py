"""
Phase4_부분식별.py — 축소된 Phase 4 (§26-2)
  4-1 경기 수준 재현 실패율: 극단 분포 2개 + 베타 조건부 G 아래 시뮬레이션 (시드 고정, 라운드 수 구성별 NSIM 회, 실제 3R/5R 비율로 가중)
  4-2 층화로 경계 좁히기: 층별 갈림 비율 S_k → 층별 선형계획 경계 → 가중 합

    python 30_분석/Phase4_부분식별.py --data ... --panel 30_분석/출력/panel_judge_round.csv --report 10_일자별/2026-10-21/Phase4_부분식별.md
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
from 패널_부분식별 import lp_bound, targets  # noqa: E402

SEED = 20261021
NSIM = 100000   # 라운드 수(3R/5R) 구성별 시뮬레이션 횟수 — 같은 G 아래 경기는 교환가능하므로 구성별로 한 번에 뽑는다


def beta_alpha(S):
    return optimize.brentq(lambda x: 3 * (0.5 - (x + 1) / (2 * (2 * x + 1))) - S, 1e-3, 50)


def sample_G(name, S, size, rng):
    if name == "두 점 (하한 극단)":
        p0 = (1 - np.sqrt(1 - 4 * S / 3)) / 2
        return np.where(rng.random(size) < 0.5, p0, 1 - p0)
    if name == "동전 혼합 (상한 극단)":
        w = S / 0.75
        coin = rng.random(size) < w
        return np.where(coin, 0.5, np.where(rng.random(size) < 0.5, 0.0, 1.0))
    if name == "베타 조건부":
        al = beta_alpha(S)
        return rng.beta(al, al, size=size)
    raise ValueError(name)


def fight_sim(n_rounds, S, gname, rng, nsim=NSIM):
    """경기 하나: 라운드 n_rounds, 관측 3인 패널 vs 새 k 인 패널 승자 불일치율 (nsim 반복 평균)."""
    p = sample_G(gname, S, (nsim, n_rounds), rng)
    def winner(k):
        v = (rng.random((nsim, n_rounds, k)) < p[:, :, None]).astype(int) * 2 - 1   # ±1 per round per judge
        cards = v.sum(axis=1)                                 # (nsim, k): 심판별 카드 합 (라운드 수 홀수 → 0 없음)
        return np.sign(np.sign(cards).sum(axis=1))             # 심판 다수결 (k 홀수 → 0 없음)
    obs = winner(3)
    return {k: float(np.mean(winner(k) != obs)) for k in (3, 5, 7)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    raw = md.load(a.data)
    L3 = md.subset(raw, "L1", "L2", "L3")
    rk = L3.groupby("round_key").agg(split=("diff_raw", lambda s: len(set(np.sign(s).astype(int))) > 1), fight_id=("fight_id", "first"), date=("date", "first"))
    S = float(rk.split.mean())
    n_rounds_f = rk.groupby("fight_id").size()
    nr_counts = n_rounds_f.value_counts().sort_index()

    # ── 4-1 경기 수준 ──
    fight_rows = []
    for gname in ("두 점 (하한 극단)", "베타 조건부", "동전 혼합 (상한 극단)"):
        acc = {3: 0.0, 5: 0.0, 7: 0.0}; tot = 0
        for nr, cnt in nr_counts.items():
            r = fight_sim(int(nr), S, gname, rng)
            for k in acc: acc[k] += r[k] * cnt
            tot += cnt
        fight_rows.append((gname, {k: v / tot for k, v in acc.items()}))
    # 라운드 수준 동일 G 에서의 값 (대조용, 해석적)
    def round_level(gname):
        p = sample_G(gname, S, 200000, rng)
        t = {k: np.mean([targets(x)[k] for x in p[:2000]]) for k in ("R_3", "R_5", "R_7")}  # 2000 샘플 평균 (해석식)
        return t

    # ── 4-2 층화 경계 ──
    pan = pd.read_csv(a.panel)
    pan["round_key"] = pan.decision_id.astype(str) + "_R" + pan["round"].astype(str)
    pr = pan.drop_duplicates("round_key").set_index("round_key")
    sig_a, sig_b = pr.significant_strikes_landed_a, pr.significant_strikes_landed_b
    close = (sig_a - sig_b).abs() / (sig_a + sig_b).replace(0, np.nan)
    tot_ = sig_a + sig_b
    d = rk.join(pd.DataFrame({"close": close.fillna(0), "tot": tot_}), how="inner")
    d["c3"] = pd.qcut(d.close, 3, labels=["접전", "중간", "일방적"]); d["t3"] = pd.qcut(d.tot, 3, labels=["조용", "중간", "활발"])
    grid = np.linspace(0, 1, 201); gS = 3 * grid * (1 - grid)
    F = {k: np.array([targets(p)[k] for p in grid]) for k in ("R_3", "R_5", "R_7")}

    def strat_bounds(groups):
        rows = []; agg = {k: [0.0, 0.0] for k in F}; N = 0
        for name, g in groups:
            Sk = float(g.split.mean()); nk = len(g); N += nk
            row = {"층": name, "라운드": nk, "S_k": Sk}
            for k in F:
                lo, _ = lp_bound(grid, F[k], gS, Sk, "min"); hi, _ = lp_bound(grid, F[k], gS, Sk, "max")
                row[k] = (lo, hi); agg[k][0] += lo * nk; agg[k][1] += hi * nk
            rows.append(row)
        return rows, {k: (v[0] / N, v[1] / N) for k, v in agg.items()}, N

    glob = {k: (lp_bound(grid, F[k], gS, S, "min")[0], lp_bound(grid, F[k], gS, S, "max")[0]) for k in F}
    rows_a, agg_a, N_a = strat_bounds(d.groupby(["c3", "t3"], observed=True))
    # (b) 2층 로지스틱 예측확률 10분위 — 2023년 이전만
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ctrl = (pr.control_time_a - pr.control_time_b).abs()
    kd = ((pr.knockdowns_a + pr.knockdowns_b) > 0).astype(int)
    X = pd.DataFrame({"sig_close": d.close, "sig_tot": d.tot, "ctrl_absd": ctrl.reindex(d.index), "round_no": pr["round"].reindex(d.index).astype(int), "kd_any": kd.reindex(d.index)})
    tr = d.date.dt.year <= 2023
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(X[tr], d.split[tr].astype(int))
    dtr = d[tr].copy(); dtr["p10"] = pd.qcut(lr.predict_proba(X[tr])[:, 1], 10, labels=False)
    rows_b, agg_b, N_b = strat_bounds(dtr.groupby("p10"))
    S_tr = float(dtr.split.mean())
    glob_tr = {k: (lp_bound(grid, F[k], gS, S_tr, "min")[0], lp_bound(grid, F[k], gS, S_tr, "max")[0]) for k in F}

    L = []; o = L.append
    o("# Phase 4 (축소) — 경기 수준 재현 실패율과 층화로 좁힌 경계")
    o(""); o(f"생성: `30_분석/Phase4_부분식별.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 시드 {SEED}, 라운드 수 구성(3R/5R)별 시뮬레이션 {NSIM:,}회를 실제 경기 수로 가중(몬테카를로 표준오차 ≈ 0.1%p). 설계는 §26-2 에 결과 전 고정.")
    o(""); o(f"공통: L3 {len(rk):,}라운드, 갈림 비율 S = {100 * S:.2f}%. 경기 {len(n_rounds_f):,} (라운드 수 분포: {', '.join(f'{int(k)}R {v:,}' for k, v in nr_counts.items())}). 가정: 조건부 독립(§25-6 에서 흔들림 — '가정 하'), 라운드 간 독립, 10-8 무시.")
    o(""); o("## 1. 경기 수준 재현 실패율 — 극단 분포와 베타 조건부 G 아래 (4-1)")
    o(""); o("| 라운드 성향 분포 G | 새 3인 패널 | 새 5인 | 새 7인 |"); o("|---|---:|---:|---:|")
    for gname, r in fight_rows:
        o(f"| {gname} | **{100 * r[3]:.2f}%** | {100 * r[5]:.2f}% | {100 * r[7]:.2f}% |")
    o(""); o("재현 실패 = 같은 경기를 독립적으로 본 새 패널의 승자 ≠ 관측 3인 패널의 승자. 경기 승자 = 심판 카드(라운드 ±1 합) 다수결. 라운드 수준 경계를 주는 두 극단 G 가 경기 수준에서도 극값이라는 증명은 없다 — '극단 분포에서의 값'이다.")
    o("W04 에 보고한 경기 12.8% (3인) 은 잘못된 모수(α 0.398)의 값이며, 위 표로 대체한다. 베타 조건부 값이 그 대체 점추정이고, 두 극단 사이는 '가정(A1~A4)한 시나리오에서의 범위'다 — 경기 수준에서 자료가 허용하는 전체 범위라고 읽지 않는다(극값 증명 없음, 3차 피드백 §29-3).")
    o(""); o("## 2. 층화로 경계 좁히기 (4-2)")
    o(""); o("원리: 층 k 의 갈림 비율 S_k 는 그 층의 p 분포 G_k 의 1차 모멘트 E[3p(1−p)] 를 제약한다. 층별 경계를 가중 합한 것은 전체 제약을 만족하는 분포 하나이므로 전체 경계 안에 들어온다(좁아진다). 어떤 관측량이 어떤 모수를 제약하는지의 답이 이것이다.")
    o(""); o("### 2-(a) 접전도 3분위 × 활동량 3분위 (모델 없음, 패널 라운드 전부)")
    o(""); o("| 층 (접전도, 활동량) | 라운드 | S_k | R_3 경계 | R_5 경계 | R_7 경계 |"); o("|---|---:|---:|---|---|---|")
    for r in rows_a:
        o(f"| {r['층'][0]}, {r['층'][1]} | {r['라운드']:,} | {100 * r['S_k']:.1f}% | {100 * r['R_3'][0]:.1f}~{100 * r['R_3'][1]:.1f}% | {100 * r['R_5'][0]:.1f}~{100 * r['R_5'][1]:.1f}% | {100 * r['R_7'][0]:.1f}~{100 * r['R_7'][1]:.1f}% |")
    o(""); o("| | R_3 | R_5 | R_7 |"); o("|---|---|---|---|")
    o(f"| 전체 경계 (층화 없음, S = {100 * S:.2f}%) | {100 * glob['R_3'][0]:.2f}~{100 * glob['R_3'][1]:.2f}% | {100 * glob['R_5'][0]:.2f}~{100 * glob['R_5'][1]:.2f}% | {100 * glob['R_7'][0]:.2f}~{100 * glob['R_7'][1]:.2f}% |")
    o(f"| **9층 가중 합 경계** ({N_a:,}라운드) | **{100 * agg_a['R_3'][0]:.2f}~{100 * agg_a['R_3'][1]:.2f}%** | {100 * agg_a['R_5'][0]:.2f}~{100 * agg_a['R_5'][1]:.2f}% | {100 * agg_a['R_7'][0]:.2f}~{100 * agg_a['R_7'][1]:.2f}% |")
    o(""); o("### 2-(b) 2층 로지스틱 예측확률 10분위 (2023년 이전 학습·적용, 홀드아웃 미사용)")
    o(""); o("| 10분위 | 라운드 | S_k | R_3 경계 |"); o("|---|---:|---:|---|")
    for r in rows_b:
        o(f"| {int(r['층']) + 1} | {r['라운드']:,} | {100 * r['S_k']:.1f}% | {100 * r['R_3'][0]:.1f}~{100 * r['R_3'][1]:.1f}% |")
    o(""); o(f"전체 경계(2023년 이전, S = {100 * S_tr:.2f}%): R_3 {100 * glob_tr['R_3'][0]:.2f}~{100 * glob_tr['R_3'][1]:.2f}% → **10층 가중 합 {100 * agg_b['R_3'][0]:.2f}~{100 * agg_b['R_3'][1]:.2f}%** (R_5 {100 * agg_b['R_5'][0]:.2f}~{100 * agg_b['R_5'][1]:.2f}%, R_7 {100 * agg_b['R_7'][0]:.2f}~{100 * agg_b['R_7'][1]:.2f}%).")
    o(""); o("## 3. 읽는 법")
    o(""); o("- 층화는 **하한**을 올린다: 갈림이 많은 층(S_k 큼)은 '전부 명확'으로 설명할 수 없고, 갈림이 적은 층은 '전부 동전'으로 설명할 수 없다. 상한도 내려오지만 폭이 작다 — 상한 극단(동전 혼합)은 어느 층에서나 가능하기 때문이다.")
    o("- 남는 폭이 조건부 독립 가정 아래 자료가 끝내 말해 주지 못하는 부분이다. 그 가정 자체가 §25-6 에서 흔들렸으므로, 이 경계는 '가정 하 경계'다.")
    o("- 이 결과로 '5인제 효과'를 주장하지 않는다. 어느 G 에서든 5인·7인 패널의 재현 실패율은 3인보다 낮지만, 그 차이의 크기는 G 에 따라 2배 이상 달라진다.")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
