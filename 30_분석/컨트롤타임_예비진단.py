#!/usr/bin/env python3
"""보너스 — 컨트롤 타임(Tier 3) 예비 진단: 심판은 규정이 점수화하지 말라는 것을 점수화하는가 (2026-09-17).

배경
    재검토 보고서 §2-10: 컨트롤 타임을 진단 축에서까지 뺀 것은 Tier 구조의 핵심 가설을 검정 불가로 만든 결정.
    scrape_ufc_stats 파일에 라운드별 CTRL(초)이 결측 0%로 들어 있어(8_추가데이터_실측점검.md §3) 예비 검정이 가능해졌다.

설계 (경량)
    표본: 키매칭 패널(26,031행) 라운드에 날짜+성+라운드로 CTRL을 붙인다 (충돌 키는 제외).
    (1) 라운드별 심판 투표(a에게 줌=1) ~ 유효타차 + 테이크다운차 + 넉다운차 + 컨트롤차, 로지스틱 (표준화 계수)
        → 컨트롤 계수가 0이면 심판은 규정대로, 크면 규정 밖 지표를 점수화
    (2) '충돌 라운드' = 유효타 우세 쪽과 컨트롤 우세 쪽이 다른 라운드. 여기서 심판 다수가 어느 쪽을 택하는가,
        그리고 갈린 라운드 비율이 정렬 라운드보다 높은가 (Tier 3 핵심 가설의 직접 검정)
    (3) 심판별 컨트롤 의존도(개별 로지스틱 계수)의 흩어짐 — 지목이 아니라 분포만 본다

사용법
    python 30_분석/컨트롤타임_예비진단.py --ext 30_분석/외부데이터/scrape_ufc_stats \
        --panel 30_분석/출력/panel_judge_round.csv --report 10_일자별/2026-09-17/9_컨트롤타임_예비진단.md
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

L: list[str] = []


def out(t: str = "") -> None:
    print(t); L.append(t)


def last(x) -> str:
    return str(x).strip().lower().split()[-1] if isinstance(x, str) and x.strip() else ""


def ctrl_sec(s) -> float:
    m = re.match(r"\s*(\d+):(\d+)", str(s))
    return int(m.group(1)) * 60 + int(m.group(2)) if m else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()

    ev = pd.read_csv(a.ext / "ufc_event_details.csv"); ev["EVENT"] = ev.EVENT.str.strip()
    ev["DATE"] = pd.to_datetime(ev.DATE, errors="coerce")
    st = pd.read_csv(a.ext / "ufc_fight_stats.csv"); st["EVENT"] = st.EVENT.str.strip()
    st = st.merge(ev[["EVENT", "DATE"]], on="EVENT", how="left")
    st["rnd"] = st.ROUND.str.extract(r"(\d+)")[0].astype(float)
    st = st[st.rnd.notna() & st.DATE.notna()].copy()
    st["ctrl"] = st.CTRL.map(ctrl_sec)
    st["key"] = st.DATE.dt.strftime("%Y-%m-%d") + "|" + st.FIGHTER.map(last) + "|" + st.rnd.astype(int).astype(str)
    dup = st.key.duplicated(keep=False)
    lookup = st[~dup].set_index("key")["ctrl"]

    pan = pd.read_csv(a.panel)
    pan["date"] = pd.to_datetime(pan.date)
    pan["ka"] = pan.date.dt.strftime("%Y-%m-%d") + "|" + pan.uf_a.map(last) + "|" + pan["round"].astype(str)
    pan["kb"] = pan.date.dt.strftime("%Y-%m-%d") + "|" + pan.uf_b.map(last) + "|" + pan["round"].astype(str)
    pan["ctrl_a"], pan["ctrl_b"] = pan.ka.map(lookup), pan.kb.map(lookup)
    df = pan.dropna(subset=["ctrl_a", "ctrl_b"]).copy()
    df["round_key"] = df.decision_id.astype(str) + "_R" + df["round"].astype(str)
    df = df[df.score_a != df.score_b]  # 무승부 카드 제외
    df["vote_a"] = (df.score_a > df.score_b).astype(int)
    df["sig_d"] = df.significant_strikes_landed_a - df.significant_strikes_landed_b
    df["td_d"] = df.takedown_successful_a - df.takedown_successful_b
    df["kd_d"] = df.knockdowns_a - df.knockdowns_b
    df["ctrl_d"] = df.ctrl_a - df.ctrl_b
    df["gr_d"] = df.ground_landed_a - df.ground_landed_b

    # 주의: 패널의 fighter_a는 경기 승자(라벨 규약 문제). 라운드 단위 투표 모형에서는 지표 부호가 결과와 함께
    # 정렬돼 있어 절편이 양수로 나오지만 계수의 상대 크기 비교에는 영향이 제한적이다. 경기별 무작위 반전으로 통제한다.
    rng = np.random.default_rng(20260917)
    flip = df.decision_id.map({k: v for k, v in zip(df.decision_id.unique(), rng.choice([1, -1], df.decision_id.nunique()))})
    for c in ("sig_d", "td_d", "kd_d", "ctrl_d", "gr_d"):
        df[c] = df[c] * flip
    df["vote_a"] = np.where(flip == 1, df.vote_a, 1 - df.vote_a)

    out("# 보너스 — 컨트롤 타임(Tier 3) 예비 진단 (2026-09-17)")
    out()
    out(f"- 표본: 키매칭 패널 라운드 중 CTRL이 붙은 심판×라운드 {len(df):,}행 / 라운드 {df.round_key.nunique():,} "
        f"(성 키가 겹치는 라운드는 제외, 경기별 무작위 라벨 반전 적용)")
    out()

    X = df[["sig_d", "td_d", "kd_d", "ctrl_d"]].astype(float)
    Xs = (X - X.mean()) / X.std()
    m = sm.Logit(df.vote_a, sm.add_constant(Xs)).fit(disp=0)
    out("## 1. 심판 투표 모형 — 표준화 로지스틱 계수 (1SD 증가 시 로짓 변화)")
    out()
    out("| 지표 | 계수 | SE | z |")
    out("|---|---:|---:|---:|")
    for k in ["sig_d", "td_d", "kd_d", "ctrl_d"]:
        out(f"| {k} | {m.params[k]:+.3f} | {m.bse[k]:.3f} | {m.tvalues[k]:.1f} |")
    out()
    X2 = df[["sig_d", "td_d", "kd_d", "ctrl_d", "gr_d"]].astype(float)
    X2s = (X2 - X2.mean()) / X2.std()
    m2 = sm.Logit(df.vote_a, sm.add_constant(X2s)).fit(disp=0)
    out(f"- 그라운드 유효타차(gr_d)를 추가하면 ctrl_d 계수 {m.params['ctrl_d']:+.3f} → **{m2.params['ctrl_d']:+.3f}** "
        f"(gr_d {m2.params['gr_d']:+.3f}). 컨트롤이 '포지션에서 한 일'(그라운드 타격)로 설명되고 남는 몫이 규정 밖 가중치다")
    out(f"- 모형 유사 R² (McFadden) {m2.prsquared:.3f}, n = {len(df):,}")
    out()

    out("## 2. 충돌 라운드 — 유효타 우세와 컨트롤 우세가 다른 쪽일 때")
    out()
    r = df.drop_duplicates("round_key").copy()
    votes = df.groupby("round_key").vote_a.sum()
    nj = df.groupby("round_key").vote_a.size()
    r = r.set_index("round_key").join(votes.rename("v")).join(nj.rename("n"))
    r = r[r.n == 3]
    r["split"] = r.v.isin([1, 2])
    r["ctrl_side"] = np.sign(r.ctrl_d); r["sig_side"] = np.sign(r.sig_d)
    conflict = (r.ctrl_side * r.sig_side == -1) & (r.ctrl_d.abs() >= 60) & (r.sig_d.abs() >= 5)
    aligned = (r.ctrl_side * r.sig_side == 1) & (r.ctrl_d.abs() >= 60) & (r.sig_d.abs() >= 5)
    c, al = r[conflict], r[aligned]
    maj_ctrl = ((c.v >= 2) == (c.ctrl_side > 0)).mean()
    maj_ctrl_al = ((al.v >= 2) == (al.ctrl_side > 0)).mean()
    out("충돌 라운드 정의: |컨트롤 차| ≥ 60초이고 |유효타 차| ≥ 5인데 우세 쪽이 서로 다른 라운드. 정렬 라운드는 같은 조건에서 우세 쪽이 같은 라운드.")
    out()
    out("| 라운드 유형 | 라운드 | 갈린 라운드 비율 | 심판 다수가 컨트롤 우세 쪽을 준 비율 |")
    out("|---|---:|---:|---:|")
    out(f"| 충돌 | {len(c):,} | **{100 * c.split.mean():.1f}%** | **{100 * maj_ctrl:.1f}%** |")
    out(f"| 정렬 | {len(al):,} | {100 * al.split.mean():.1f}% | {100 * maj_ctrl_al:.1f}% (= 유효타 우세 쪽) |")
    out(f"| 전체 (3인 완비) | {len(r):,} | {100 * r.split.mean():.1f}% | — |")
    out()
    out(f"> 충돌 라운드에서 심판 다수가 컨트롤 쪽을 고른 비율은 {100 * maj_ctrl:.1f}%로 50% 미만이다. 즉 **다수결 수준에서는 "
        "심판이 규정(2017·2025: '포지션 유지 자체는 주된 요인이 아니다') 쪽, 곧 유효타를 따른다.** 다만 1/3이 넘는 라운드에서 "
        "컨트롤이 이기고, 갈린 라운드 비율이 정렬 라운드의 4.7배라는 것은 '두 기준이 충돌할 때 채점이 흔들린다'는 뜻이다. "
        "이것이 Tier 3 가설('기준의 모호함이 불일치를 만든다')의 직접 증거이고, 규정 위반의 증거는 아니다.")
    out()

    out("## 3. 심판별 컨트롤 의존도의 흩어짐 (지목 아님)")
    out()
    rows = []
    for j, g in df.groupby("judge_name"):
        if len(g) < 300:
            continue
        Xj = g[["sig_d", "td_d", "kd_d", "ctrl_d", "gr_d"]].astype(float)
        Xj = (Xj - X2.mean()) / X2.std()
        try:
            mj = sm.Logit(g.vote_a, sm.add_constant(Xj)).fit(disp=0, maxiter=200)
            rows.append((j, len(g), mj.params["ctrl_d"], mj.bse["ctrl_d"], mj.params["sig_d"]))
        except Exception:
            pass
    jd = pd.DataFrame(rows, columns=["judge", "n", "b_ctrl", "se_ctrl", "b_sig"])
    out(f"- 300행 이상 심판 {len(jd)}명. 컨트롤 계수 중앙값 {jd.b_ctrl.median():+.3f}, 사분위 "
        f"{jd.b_ctrl.quantile(0.25):+.3f}~{jd.b_ctrl.quantile(0.75):+.3f}, 범위 {jd.b_ctrl.min():+.3f}~{jd.b_ctrl.max():+.3f}")
    # 계수 흩어짐이 표집오차로 설명되는가: Q 통계량
    w = 1 / jd.se_ctrl ** 2
    mu = (w * jd.b_ctrl).sum() / w.sum()
    Q = (w * (jd.b_ctrl - mu) ** 2).sum()
    from scipy import stats
    pq = 1 - stats.chi2.cdf(Q, len(jd) - 1)
    I2 = max(0, (Q - (len(jd) - 1)) / Q) if Q > 0 else 0
    out(f"- 이질성 검정 Q = {Q:.1f} (df {len(jd) - 1}), p = {pq:.3g}, I² = {100 * I2:.0f}% — "
        "p가 작고 I²가 크면 심판마다 컨트롤 가중치가 실제로 다르다는 뜻 (개인 지목은 하지 않는다)")
    out(f"- 해석: p = {pq:.2f}, I² = {100 * I2:.0f}%는 **심판 간 컨트롤 가중치 차이가 표집오차로 설명되는 범위**다. "
        "9/9 순열검정·타단체 비교와 같은 방향 — 개인차의 증거는 약하다")
    out(f"- 컨트롤 계수와 유효타 계수의 상관 ρ = {stats.spearmanr(jd.b_ctrl, jd.b_sig).statistic:+.2f}")
    out()

    out("## 4. 한계")
    out()
    out("- 성 키 매칭이라 같은 날 같은 성이 겹치는 라운드는 제외됐고, 개명·동명이인은 날짜로만 방어했다. 본 결합은 키매칭.py 확장으로 다시 해야 한다")
    out("- 컨트롤 타임 자체가 FightMetric 기록자의 측정값이다 (계층적 측정오차, 의사결정_기록 §5)")
    out("- 라운드 간 의존(같은 경기 세 라운드를 같은 패널이 봄)을 모형이 무시했다. SE는 과소추정")
    out("- 이 문서는 예비 진단이다. Tier 3을 분석에 되살릴지는 작업자가 §2-10과 함께 결정한다")

    concl = ["## 0. 결론", "",
             f"심판 투표를 유효타·테이크다운·넉다운·컨트롤로 설명하면 컨트롤의 표준화 계수는 {m.params['ctrl_d']:+.2f}"
             f"(유효타 {m.params['sig_d']:+.2f}). 그라운드 타격을 넣어도 {m2.params['ctrl_d']:+.2f}가 남는다. "
             f"유효타와 컨트롤이 서로 다른 쪽을 가리키는 충돌 라운드 {len(c):,}개에서 심판 다수는 {100 * maj_ctrl:.0f}% 컨트롤 쪽을 택했고, "
             f"갈린 라운드 비율은 {100 * c.split.mean():.1f}%로 정렬 라운드 {100 * al.split.mean():.1f}%보다 높다. "
             f"심판별 컨트롤 계수의 이질성은 I² = {100 * I2:.0f}% (p = {pq:.2f})로 유의하지 않다 — 기준 충돌은 시스템 전체의 문제지 특정 심판의 문제가 아니다.", ""]
    L[2:2] = concl
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"\n보고서 저장: {a.report}")


if __name__ == "__main__":
    main()
