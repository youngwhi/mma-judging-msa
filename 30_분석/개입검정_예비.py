#!/usr/bin/env python3
"""2025-08 규정 개정(impact→damage)의 개입효과 예비 검정.

목적
    작업자의 예상은 "규정이 바뀐 것으로 측정시스템이 눈에 띄게 바뀌지는 않았을 것"이다.
    이것을 가정으로 두지 않고 결과 지표로 확인한다. 즉 체제를 미리 나누지 않고,
    2025-08-06 전후로 측정시스템 지표가 달라졌는지를 검정한다.

    ★ 이것은 예비 검정이다. 사전기간이 7개월(2025-01-11~2025-08-05)뿐이라
      단절적 시계열(ITS)의 요건인 '충분한 기저선'을 만족하지 못한다.
      전 기간(2001~) 수집 후 다시 돌려야 한다. 여기서 나온 값은 방법이 도는지와
      효과의 대략적 크기를 보는 용도다.

측정시스템 지표 4종
    1. 라운드 만장일치율   — 3심판이 같은 승자를 지목한 라운드 비율
    2. Fleiss' Kappa       — 우연 일치를 보정한 일치도
    3. %GRR 유사 지표      — 라운드를 부품으로 본 일원배치 분산성분
    4. 스플릿 판정 비율    — 경기 단위

설계상 이점
    라운드마다 정확히 심판 3명이 배정된다. 즉 **라운드 단위에서는 균형 설계**다.
    (경기마다 심판이 다르므로 심판은 교차가 아니라 중첩이다. 심판 개인의 엄격도를
     분리하려면 혼합모형이 필요하고, 그건 Phase 2의 REML 작업이다.
     여기서는 적률법으로 거칠게 분리해 방향만 본다.)

검정
    비율 지표는 2비율 z검정, 나머지는 경기 단위 군집 부트스트랩 95% 신뢰구간.
    경기 내 라운드는 상관되므로 라운드가 아니라 **경기를 재표집**한다.

사용법
    python 개입검정_예비.py --data ./run --cut 2025-08-06 --report out.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RNG = np.random.default_rng(20260908)


# ── 데이터 ──────────────────────────────────────────────────────────────────


def load(data_dir: Path) -> pd.DataFrame:
    s = pd.read_csv(data_dir / "scores_long.csv")
    d = pd.read_csv(data_dir / "decisions.csv")
    df = s.merge(d[["decision_id", "event_date", "event_name"]], on="decision_id", how="left")
    df["event_date"] = pd.to_datetime(df["event_date"], format="%B %d, %Y", errors="coerce")
    df = df.dropna(subset=["event_date"])
    # 심판이 매긴 점수차. +면 fighter_a 우세.
    df["diff"] = df["score_a"] - df["score_b"]
    df["winner_code"] = np.sign(df["diff"])          # 1=A, -1=B, 0=무승부
    df["round_key"] = df["decision_id"].astype(str) + "_R" + df["round"].astype(str)
    return df


# ── 지표 ────────────────────────────────────────────────────────────────────


def unanimity(df: pd.DataFrame) -> float:
    """라운드 만장일치율 — 3심판이 같은 승자를 지목한 비율."""
    g = df.groupby("round_key").winner_code.nunique()
    return (g == 1).mean()


def fleiss_kappa(df: pd.DataFrame) -> float:
    """Fleiss' Kappa. 범주 = 라운드 승자 {A, B, 무승부}, 평가자 3명."""
    tab = (df.pivot_table(index="round_key", columns="winner_code",
                          values="judge_id", aggfunc="count")
             .fillna(0).to_numpy())
    n = tab.sum(axis=1)
    if not np.all(n == n[0]):                        # 균형 아니면 제외
        keep = n == 3
        tab, n = tab[keep], n[keep]
    N, k = tab.shape
    nn = n[0]
    P_i = ((tab ** 2).sum(axis=1) - nn) / (nn * (nn - 1))
    P_bar = P_i.mean()
    p_j = tab.sum(axis=0) / (N * nn)
    P_e = (p_j ** 2).sum()
    return (P_bar - P_e) / (1 - P_e) if P_e < 1 else np.nan


def variance_components(df: pd.DataFrame) -> dict:
    """라운드를 부품으로 본 일원배치 분산성분 (균형, 라운드당 심판 3명).

    σ²_within : 같은 라운드를 본 심판들 사이의 변동 = 측정시스템 변동
    σ²_round  : 라운드 자체의 변동 = 부품 변동
    %GRR      : σ_within / sqrt(σ²_within + σ²_round)
    """
    g = df.groupby("round_key")["diff"]
    n_per = g.size()
    bal = n_per[n_per == 3].index
    sub = df[df.round_key.isin(bal)]
    g = sub.groupby("round_key")["diff"]

    grand = sub["diff"].mean()
    means = g.mean()
    N, n = len(means), 3
    ss_b = n * ((means - grand) ** 2).sum()
    ss_w = ((sub["diff"] - sub.round_key.map(means)) ** 2).sum()
    ms_b = ss_b / (N - 1)
    ms_w = ss_w / (N * (n - 1))
    var_w = ms_w
    var_r = max((ms_b - ms_w) / n, 0.0)
    total = var_w + var_r
    return {
        "sigma2_within": var_w,
        "sigma2_round": var_r,
        "pct_grr": 100 * np.sqrt(var_w) / np.sqrt(total) if total > 0 else np.nan,
        "n_rounds": N,
    }


def judge_severity_var(df: pd.DataFrame) -> dict:
    """심판 엄격도 분산을 적률법으로 거칠게 분리한다.

    각 심판-라운드의 잔차(라운드 평균 대비 편차)를 심판별로 평균내면 엄격도 추정치가 된다.
    표본 오차가 섞이므로 그만큼 빼준다. 정식 추정은 Phase 2의 REML 혼합모형이 한다.
    """
    means = df.groupby("round_key")["diff"].transform("mean")
    resid = df["diff"] - means
    tmp = df.assign(resid=resid)
    per = tmp.groupby("judge_id")["resid"].agg(["mean", "count"])
    var_resid = resid.var(ddof=1)
    naive = per["mean"].var(ddof=1)
    corrected = max(naive - (var_resid * (1 / per["count"]).mean()), 0.0)
    return {"severity_var_naive": naive, "severity_var_corrected": corrected,
            "n_judges": len(per)}


def split_rate(df: pd.DataFrame) -> float:
    """경기 단위 스플릿 비율 — 심판 총점이 지목한 승자가 갈린 경기."""
    tot = df.groupby(["decision_id", "judge_id"])["diff"].sum().reset_index()
    tot["w"] = np.sign(tot["diff"])
    g = tot.groupby("decision_id").w.nunique()
    return (g > 1).mean()


def all_metrics(df: pd.DataFrame) -> dict:
    vc = variance_components(df)
    sv = judge_severity_var(df)
    return {
        "만장일치율": unanimity(df),
        "Fleiss_Kappa": fleiss_kappa(df),
        "%GRR": vc["pct_grr"],
        "σ²_심판간": vc["sigma2_within"],
        "σ²_라운드": vc["sigma2_round"],
        "심판엄격도분산": sv["severity_var_corrected"],
        "스플릿비율": split_rate(df),
    }


# ── 부트스트랩 ──────────────────────────────────────────────────────────────


def cluster_bootstrap_diff(pre: pd.DataFrame, post: pd.DataFrame, B: int = 2000) -> dict:
    """경기를 재표집해 (사후 - 사전) 차이의 95% 신뢰구간을 구한다."""
    keys = ["만장일치율", "Fleiss_Kappa", "%GRR", "심판엄격도분산", "스플릿비율"]
    pre_ids = pre.decision_id.unique()
    post_ids = post.decision_id.unique()
    pre_g = {k: v for k, v in pre.groupby("decision_id")}
    post_g = {k: v for k, v in post.groupby("decision_id")}
    out = {k: [] for k in keys}
    for _ in range(B):
        a = pd.concat([pre_g[i] for i in RNG.choice(pre_ids, len(pre_ids), replace=True)])
        b = pd.concat([post_g[i] for i in RNG.choice(post_ids, len(post_ids), replace=True)])
        ma, mb = all_metrics(a), all_metrics(b)
        for k in keys:
            out[k].append(mb[k] - ma[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}


def two_prop_z(x1: int, n1: int, x2: int, n2: int) -> float:
    p = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return np.nan
    z = (x2 / n2 - x1 / n1) / se
    return float(2 * (1 - stats.norm.cdf(abs(z))))


# ── 실행 ────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cut", default="2025-08-06", help="개입 시점")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    df = load(args.data)
    pre = df[df.event_date < args.cut]
    post = df[df.event_date >= args.cut]

    lines: list[str] = []
    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    out(f"# 2025-08 개정 개입효과 — 예비 검정")
    out()
    out(f"- 개입 시점: **{args.cut}** (`impact` → `damage` 채점 기준 문구 변경)")
    out(f"- 사전: {pre.event_date.min():%Y-%m-%d} ~ {pre.event_date.max():%Y-%m-%d} "
        f"({pre.decision_id.nunique()}경기 / {pre.round_key.nunique()}라운드)")
    out(f"- 사후: {post.event_date.min():%Y-%m-%d} ~ {post.event_date.max():%Y-%m-%d} "
        f"({post.decision_id.nunique()}경기 / {post.round_key.nunique()}라운드)")
    out()
    out("> **예비 검정이다.** 사전기간이 7개월뿐이라 단절적 시계열의 기저선 요건을 "
        "만족하지 못한다. 전 기간 수집 후 재실행이 필요하다.")
    out()

    m_pre, m_post = all_metrics(pre), all_metrics(post)
    out("## 지표 비교")
    out()
    out("| 지표 | 사전 | 사후 | 차이 |")
    out("|---|---:|---:|---:|")
    for k in m_pre:
        a, b = m_pre[k], m_post[k]
        out(f"| {k} | {a:.4f} | {b:.4f} | {b - a:+.4f} |")
    out()

    out("## 통계적 유의성")
    out()
    # 비율 지표는 z검정
    u_pre = pre.groupby("round_key").winner_code.nunique().eq(1)
    u_post = post.groupby("round_key").winner_code.nunique().eq(1)
    p_unan = two_prop_z(u_pre.sum(), len(u_pre), u_post.sum(), len(u_post))

    def split_counts(d):
        t = d.groupby(["decision_id", "judge_id"])["diff"].sum().reset_index()
        t["w"] = np.sign(t["diff"])
        g = t.groupby("decision_id").w.nunique()
        return int((g > 1).sum()), len(g)
    sp_pre, spn_pre = split_counts(pre)
    sp_post, spn_post = split_counts(post)
    p_split = two_prop_z(sp_pre, spn_pre, sp_post, spn_post)

    out(f"- 만장일치율 2비율 z검정: **p = {p_unan:.3f}**")
    out(f"- 스플릿비율 2비율 z검정: **p = {p_split:.3f}** "
        f"({sp_pre}/{spn_pre} → {sp_post}/{spn_post})")
    out()

    print(f"  부트스트랩 {args.boot}회 (경기 단위 재표집) 실행 중...", flush=True)
    ci = cluster_bootstrap_diff(pre, post, B=args.boot)
    out(f"경기 단위 군집 부트스트랩 {args.boot:,}회로 구한 (사후−사전) 95% 신뢰구간:")
    out()
    out("| 지표 | 차이 | 95% CI | 0 포함 |")
    out("|---|---:|---|---|")
    for k, (lo, hi) in ci.items():
        d = m_post[k] - m_pre[k]
        mark = "예 — 유의하지 않음" if lo <= 0 <= hi else "**아니오 — 유의**"
        out(f"| {k} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {mark} |")
    out()

    out("## 구성 변화 점검 (교란 요인)")
    out()
    out("| 항목 | 사전 | 사후 |")
    out("|---|---:|---:|")
    out(f"| 고유 심판 수 | {pre.judge_id.nunique()} | {post.judge_id.nunique()} |")
    shared = len(set(pre.judge_id) & set(post.judge_id))
    out(f"| 양 기간 공통 심판 | {shared} | {shared} |")
    for label, d in (("사전", pre), ("사후", post)):
        pass
    r5_pre = pre.groupby("decision_id")["round"].max().eq(5).mean()
    r5_post = post.groupby("decision_id")["round"].max().eq(5).mean()
    out(f"| 5라운드 경기 비율 | {r5_pre:.3f} | {r5_post:.3f} |")
    out()
    out("심판 구성이 바뀌면 개정 효과와 구별되지 않는다. 공통 심판만으로 재검정하는 것이 "
        "다음 단계다(전 기간 수집 후).")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n보고서 저장: {args.report}")


if __name__ == "__main__":
    main()
