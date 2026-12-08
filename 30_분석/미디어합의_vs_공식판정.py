#!/usr/bin/env python3
"""항목 6 — 미디어 스코어카드(경기 합계)로 보는 제2 평가자 집단의 재현성 (2026-09-17).

왜
    반복성(같은 사람이 두 번 채점)은 없지만, 같은 경기를 본 **다른 평가자 집단**(매체 기자)이 있다.
    참값 없이 두 집단의 일치/불일치를 비교하면 "심판 3인 패널의 갈림이 심판 특유의 현상인가,
    경기 자체의 모호함인가"에 부분적인 답이 나온다. 이미 있는 media_scores.csv만 쓴다.

주의
    매체 점수는 대개 실시간 트위터 채점을 옮긴 것이라 사후 앵커링이 팬보다 약할 가능성이 있으나
    **확인 안 됨**. 경기 합계만 있으므로 라운드 단위 분석은 불가.

지표
    (1) 경기별 매체 수, 매체 합의(다수 매체가 고른 승자) ≠ 공식 승자 비율
    (2) 매체 내부 갈림: 소수 쪽 매체 비율. 3인 패널과 비교하려면 매체 3명을 무작위 추출해 '스플릿' 비율을 낸다
    (3) 심판 스플릿 판정 여부 × 매체 갈림 교차표
    (4) 매체 수와 매체 갈림의 관계 (표본 크기 효과)

사용법
    python 30_분석/미디어합의_vs_공식판정.py --data <dir> <dir> --report 10_일자별/2026-09-17/6_미디어합의_vs_공식판정.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmadata as md  # noqa: E402

L: list[str] = []


def out(t: str = "") -> None:
    print(t); L.append(t)


def last(x) -> str:
    return str(x).strip().lower().split()[-1] if isinstance(x, str) and x.strip() else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--seed", type=int, default=20260917)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    raw = md.load(a.data)
    L3 = md.subset(raw, "L1", "L2", "L3")
    ms = pd.concat([pd.read_csv(d / "media_scores.csv") for d in a.data], ignore_index=True).drop_duplicates()
    meta = L3.drop_duplicates("fight_id").set_index("fight_id")[["winner", "loser", "date"]]
    card = L3.groupby(["fight_id", "judge_id"])["diff_raw"].sum()
    fw = card.groupby("fight_id").agg(lambda s: ((s > 0).sum(), (s < 0).sum(), (s == 0).sum()))
    meta["split_dec"] = fw.map(lambda t: t[0] == 2 and t[1] == 1)
    meta["unan_dec"] = fw.map(lambda t: t[0] == 3)
    votes = (L3["diff_raw"] > 0).groupby(L3["round_key"]).sum()
    rk_f = L3.drop_duplicates("round_key").set_index("round_key")["fight_id"]
    meta["split_round_share"] = votes.isin([1, 2]).groupby(rk_f).mean()

    ms["fight_id"] = ms["decision_id"].astype(str)
    ms = ms[ms.fight_id.isin(meta.index)].copy()
    ms["w_last"] = ms.fight_id.map(meta.winner).map(last)
    ms["l_last"] = ms.fight_id.map(meta.loser).map(last)
    ms["pick_last"] = ms["winner"].map(last)
    ms["pick"] = np.where(ms.pick_last == ms.w_last, "W",
                 np.where(ms.pick_last == ms.l_last, "L", "?"))
    # 무승부 점수(예: 28-28)는 pick이 '?'거나 'Draw'로 들어올 수 있다
    ms["draw_score"] = ms["score"].astype(str).str.match(r"^(\d+)-\1$")
    ms.loc[ms.draw_score, "pick"] = "D"

    out("# 항목 6 — 미디어 합의 vs 공식 판정 (2026-09-17)")
    out()
    out(f"- 미디어 스코어카드 {len(ms):,}행, 경기 {ms.fight_id.nunique():,} (판정 경기 {len(meta):,} 중 "
        f"{100 * ms.fight_id.nunique() / len(meta):.1f}%), 매체 {ms.outlet.nunique():,}개")
    unk = (ms.pick == "?").mean()
    out(f"- 승자 이름 매칭 실패(성 불일치) {100 * unk:.1f}% — 이 행은 집계에서 뺀다")
    ms = ms[ms.pick != "?"]
    out()

    g = ms.groupby("fight_id").agg(n_media=("pick", "size"),
                                   n_W=("pick", lambda s: (s == "W").sum()),
                                   n_L=("pick", lambda s: (s == "L").sum()),
                                   n_D=("pick", lambda s: (s == "D").sum()))
    g["media_majority"] = np.where(g.n_W > g.n_L, "W", np.where(g.n_L > g.n_W, "L", "tie"))
    g["media_minority_share"] = g[["n_W", "n_L"]].min(axis=1) / (g.n_W + g.n_L).replace(0, np.nan)
    g = g.join(meta)
    all_draw = (g.n_W + g.n_L) == 0
    g3 = g[(g.n_media >= 3) & ~all_draw]
    n_alldraw = int(((g.n_media >= 3) & all_draw).sum())
    out("## 1. 매체 합의와 공식 승자")
    out()
    out(f"- 매체 전원이 무승부로 채점한 경기 {n_alldraw}건은 제외 (승자 선택이 정의되지 않음)")
    out(f"- 매체 3곳 이상인 경기 {len(g3):,}건, 경기당 매체 수 중앙값 {g3.n_media.median():.0f} "
        f"(하위 10% {g3.n_media.quantile(0.1):.0f}, 상위 10% {g3.n_media.quantile(0.9):.0f})")
    dis = (g3.media_majority == "L").mean()
    tie = (g3.media_majority == "tie").mean()
    out(f"- **매체 다수가 공식 승자와 다른 쪽을 고른 경기: {100 * dis:.1f}%** (동수 {100 * tie:.1f}%)")
    out(f"- 매체 전원이 공식 승자를 고른 경기: {100 * (g3.n_L == 0).mean():.1f}% / "
        f"매체 전원이 반대쪽: {100 * (g3.n_W == 0).mean():.1f}%")
    out()
    out("| 심판 판정 | 경기 | 매체 다수 ≠ 공식 승자 | 매체 소수 쪽 비율(평균) | 매체 전원일치 |")
    out("|---|---:|---:|---:|---:|")
    for lab, m in [("만장일치", g3.unan_dec), ("스플릿(2-1)", g3.split_dec),
                   ("기타(머저리티 등)", ~(g3.unan_dec | g3.split_dec))]:
        s = g3[m]
        if len(s) == 0:
            continue
        out(f"| {lab} | {len(s):,} | {100 * (s.media_majority == 'L').mean():.1f}% | "
            f"{100 * s.media_minority_share.mean():.1f}% | {100 * (s.media_minority_share == 0).mean():.1f}% |")
    out()
    out("> 스플릿 판정에서도 매체 다수가 공식 승자와 어긋나는 비율이 얼마인지가 핵심이다. "
        "이 값이 높으면 '심판 소수의견이 틀린 것'이 아니라 '경기가 모호한 것'에 가깝다.")
    out()

    # 매체 3인 무작위 패널의 스플릿 비율 — 심판 3인 패널과 같은 조건으로 비교
    out("## 2. 매체 3인 무작위 패널의 '스플릿' 비율 — 심판 3인과 같은 조건")
    out()
    g5 = g[g.n_media >= 5].copy()
    picks = ms[ms.fight_id.isin(g5.index) & ms.pick.isin(["W", "L"])].groupby("fight_id")["pick"].apply(list)
    B = 200
    sp = []
    for fid, lst in picks.items():
        arr = np.array(lst)
        if len(arr) < 3:
            continue
        # 비복원 추출 — 같은 매체가 한 패널에 두 번 들어가면 갈림이 기계적으로 줄어든다
        draws = np.stack([rng.choice(arr, size=3, replace=False) for _ in range(B)])
        nW = (draws == "W").sum(axis=1)
        sp.append(((nW == 1) | (nW == 2)).mean())
    sp = np.array(sp)
    judge_split = meta.loc[g5.index, "split_dec"].mean()
    judge_nonunan = 1 - meta.loc[g5.index, "unan_dec"].mean()
    out(f"- 매체 5곳 이상 경기 {len(sp):,}건에서 매체 3곳을 무작위로 뽑아 2-1로 갈리는 비율(200회 평균): "
        f"**{100 * sp.mean():.1f}%** (비복원 추출)")
    out(f"- 같은 경기들의 실제 심판 스플릿 판정 비율: **{100 * judge_split:.1f}%** (비만장일치 {100 * judge_nonunan:.1f}%)")
    out()
    out("> 두 값이 비슷하면 '3인 패널이 갈리는 정도'는 심판 특유가 아니라 경기 모호함의 함수라는 뜻이고, "
        "매체 쪽이 훨씬 낮으면 심판 쪽에 추가 잡음이 있다는 뜻이다. 다만 매체는 서로의 점수를 보고 "
        "채점할 수 있어(트위터 실시간) 독립성이 심판보다 약할 가능성이 있다 — 확인 안 됨.")
    out()

    # 심판 갈림 vs 매체 갈림 상관
    out("## 3. 심판 갈림과 매체 갈림의 관계")
    out()
    rho = stats.spearmanr(g3.split_round_share, g3.media_minority_share, nan_policy="omit")
    out(f"- 경기별 갈린 라운드 비율(심판) vs 매체 소수 쪽 비율: Spearman ρ = **{rho.statistic:.3f}** "
        f"(p = {rho.pvalue:.2g}, n = {len(g3):,})")
    q = pd.qcut(g3.media_minority_share.rank(method="first"), 4, labels=["Q1 매체 일치", "Q2", "Q3", "Q4 매체 갈림"])
    t = g3.groupby(q, observed=True).agg(n=("n_media", "size"), split_dec=("split_dec", "mean"),
                                        split_round=("split_round_share", "mean"),
                                        mm=("media_minority_share", "mean"))
    out()
    out("| 매체 갈림 4분위 | 경기 | 매체 소수 비율 | 심판 스플릿 판정 | 갈린 라운드 비율 |")
    out("|---|---:|---:|---:|---:|")
    for k, r in t.iterrows():
        out(f"| {k} | {int(r.n):,} | {100 * r.mm:.1f}% | {100 * r.split_dec:.1f}% | {100 * r.split_round:.1f}% |")
    out()
    ratio = t.iloc[-1].split_dec / max(t.iloc[0].split_dec, 1e-9)
    out(f"- 매체가 가장 갈린 경기군 vs 가장 일치한 경기군의 심판 스플릿 비율: **{ratio:.1f}배**")
    out()

    out("## 4. 한계")
    out()
    out("- 경기 합계만 있어 라운드 단위 비교 불가")
    out("- 매체 채점의 시점·독립성(서로 참조 여부) **확인 안 됨**. 사후 앵커링이 팬보다 약하다는 것도 가정")
    out("- 매체 수가 적은 경기(3~4곳)는 소수 비율이 거칠다. 2절은 5곳 이상만 썼다")
    out("- 승자 매칭은 성 기준. 동명이인·개명은 경기 내 두 선수 사이에서만 구분하면 되므로 위험은 작다")

    # 결론
    concl = ["## 0. 결론", "",
             f"매체 3곳 이상인 판정 경기 {len(g3):,}건에서 **매체 다수가 공식 승자와 다른 쪽을 고른 비율은 {100 * dis:.1f}%**다. "
             f"심판 스플릿 판정 경기에서는 그 비율이 {100 * (g3[g3.split_dec].media_majority == 'L').mean():.1f}%다. "
             f"매체 3곳을 무작위로 뽑아 3인 패널을 만들면 2-1로 갈리는 비율이 {100 * sp.mean():.1f}%로, "
             f"같은 경기들의 심판 스플릿 비율 {100 * judge_split:.1f}%와 비교된다. "
             f"심판 갈림과 매체 갈림의 상관은 ρ = {rho.statistic:.2f}.", ""]
    L[2:2] = concl

    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"\n보고서 저장: {a.report}")


if __name__ == "__main__":
    main()
