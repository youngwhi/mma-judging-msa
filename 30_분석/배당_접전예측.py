#!/usr/bin/env python3
"""항목 2 — 베팅 배당이 '갈리는 경기'를 사전에 예측하는가 (2026-09-17).

왜
    재검토 보고서 §2-9: 판정 재검토는 규정상 작동기가 없고, 실재하는 작동기는 '경기 전 심판 수 배정'뿐이다.
    그러려면 경기 전 정보로 접전 여부를 예측해야 한다. 가장 싼 후보가 베팅 배당이다.

데이터
    30_분석/외부데이터/ufc-master.csv  (GitHub shortlikeafox/ultimate_ufc_dataset = Kaggle mdabbert)
    R_odds/B_odds 머니라인(미국식), r_dec_odds/b_dec_odds 판정승 프롭, date, R_fighter/B_fighter, Winner
    배당 시점(오픈/클로즈)과 북메이커는 데이터셋 문서에 명시돼 있지 않다 → 한계로 적는다.

매칭
    mmadecisions decisions.csv (winner/loser/event_date) ↔ ufc-master (R/B fighter, date)
    날짜 ±1일 + 양쪽 성(last token) 일치. 성만 쓰므로 동명이인 위험은 날짜로 막는다.

지표
    p_R, p_B = 머니라인 내재확률(비그 제거). gap = |p_R − p_B|  (0=완전 접전, 1=완전 일방)
    반응 1: 스플릿/머저리티 판정 (경기 수준)   반응 2: 갈린 라운드 비율 (라운드 수준)
    반응 3: 언더독 승리(참고)

사용법
    python 30_분석/배당_접전예측.py --data <dir> <dir> --odds 30_분석/외부데이터/ufc-master.csv \
        --report 10_일자별/2026-09-17/2_배당_접전예측.md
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


def implied(o: float) -> float:
    if pd.isna(o):
        return np.nan
    return 100 / (o + 100) if o > 0 else -o / (-o + 100)


def auc(y: np.ndarray, s: np.ndarray) -> float:
    m = ~(np.isnan(s) | np.isnan(y))
    y, s = y[m], s[m]
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--odds", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()

    raw = md.load(a.data)
    L3 = md.subset(raw, "L1", "L2", "L3")
    # 경기 수준 요약: 심판 카드 → 스플릿 여부, 갈린 라운드 비율
    card = L3.groupby(["fight_id", "judge_id"])["diff_raw"].sum()
    fw = card.groupby("fight_id").agg(lambda s: ((s > 0).sum(), (s < 0).sum(), (s == 0).sum()))
    votes = (L3["diff_raw"] > 0).groupby(L3["round_key"]).sum()
    rsplit = votes.isin([1, 2]).groupby(L3.drop_duplicates("round_key").set_index("round_key")["fight_id"]).mean()
    meta = L3.drop_duplicates("fight_id").set_index("fight_id")[["date", "winner", "loser", "event_name"]]
    fights = meta.join(pd.DataFrame({"split_dec": fw.map(lambda t: t[0] == 2 and t[1] == 1),
                                     "nonunan_dec": fw.map(lambda t: not (t[0] == 3))}))
    fights = fights.join(rsplit.rename("split_round_share"))
    fights["w_last"], fights["l_last"] = fights.winner.map(last), fights.loser.map(last)

    od = pd.read_csv(a.odds)
    od["date"] = pd.to_datetime(od["date"], errors="coerce")
    od["r_last"], od["b_last"] = od.R_fighter.map(last), od.B_fighter.map(last)
    od["pR_raw"], od["pB_raw"] = od.R_odds.map(implied), od.B_odds.map(implied)
    s = od.pR_raw + od.pB_raw
    od["pR"], od["pB"] = od.pR_raw / s, od.pB_raw / s
    od["gap"] = (od.pR - od.pB).abs()
    od["fav_p"] = od[["pR", "pB"]].max(axis=1)
    od["pdecR"], od["pdecB"] = od.r_dec_odds.map(implied), od.b_dec_odds.map(implied)
    od["p_dec_any"] = od.pdecR.fillna(0) + od.pdecB.fillna(0)  # 판정승 프롭 합(비그 포함, 참고용)

    out("# 항목 2 — 베팅 배당의 접전 예측력 (2026-09-17)")
    out()
    out(f"- 배당 데이터: `{a.odds.name}` {len(od):,}행, {od.date.min():%Y-%m-%d} ~ {od.date.max():%Y-%m-%d}, "
        f"머니라인 결측 {od.R_odds.isna().mean() * 100:.1f}%")
    out(f"- 판정 경기(mmadecisions, 3인 완비): {len(fights):,}건")
    out()

    # 매칭
    rows = []
    od_by_date = {d: g for d, g in od.groupby(od.date.dt.normalize())}
    for fid, f in fights.iterrows():
        if pd.isna(f.date):
            rows.append((fid, None, "날짜없음")); continue
        cand = pd.concat([od_by_date.get(f.date.normalize() + pd.Timedelta(days=k), od.iloc[0:0])
                          for k in (-1, 0, 1)])
        m1 = cand[((cand.r_last == f.w_last) & (cand.b_last == f.l_last))]
        m2 = cand[((cand.r_last == f.l_last) & (cand.b_last == f.w_last))]
        if len(m1) == 1:
            rows.append((fid, m1.index[0], "R=승자"))
        elif len(m2) == 1:
            rows.append((fid, m2.index[0], "B=승자"))
        elif len(m1) + len(m2) == 0:
            rows.append((fid, None, "미매칭"))
        else:
            rows.append((fid, None, "중복"))
    mt = pd.DataFrame(rows, columns=["fight_id", "od_idx", "status"]).set_index("fight_id")
    out("## 1. 매칭")
    out()
    vc = mt.status.value_counts()
    out("| 상태 | 건수 |")
    out("|---|---:|")
    for k, v in vc.items():
        out(f"| {k} | {v:,} |")
    cov = fights.date <= od.date.max()
    matched = mt.od_idx.notna()
    out()
    out(f"- 배당 커버리지 안(~{od.date.max():%Y-%m-%d}) 판정 {cov.sum():,}건 중 매칭 "
        f"{(matched & cov).sum():,}건 (**{100 * (matched & cov).sum() / cov.sum():.1f}%**)")
    df = fights.join(mt).dropna(subset=["od_idx"])
    o = od.loc[df.od_idx.astype(int)].set_index(df.index)
    df = df.join(o[["pR", "pB", "gap", "fav_p", "pdecR", "pdecB", "p_dec_any", "R_odds", "B_odds"]])
    # 승자 쪽 내재확률
    df["p_winner"] = np.where(df.status == "R=승자", df.pR, df.pB)
    df["underdog_won"] = df.p_winner < 0.5
    # 정합성: 배당 우세자가 실제 승자인 비율
    out(f"- 정합성 점검 — 배당 우세자가 판정승한 비율: **{100 * (~df.underdog_won).mean():.1f}%** "
        f"(매칭이 틀렸다면 50% 근처). 판정 경기만이라 전체 경기보다 낮은 것이 정상")
    out()

    # 접전 예측력
    out("## 2. 배당 격차(gap = |p_R − p_B|)와 판정 갈림")
    out()
    df["gap_q"] = pd.qcut(df.gap, 5, labels=["Q1 접전", "Q2", "Q3", "Q4", "Q5 일방"])
    g = df.groupby("gap_q", observed=True).agg(n=("gap", "size"), gap_mid=("gap", "median"),
                                              split_dec=("split_dec", "mean"),
                                              nonunan=("nonunan_dec", "mean"),
                                              split_round=("split_round_share", "mean"),
                                              underdog=("underdog_won", "mean"))
    out("| 배당 격차 5분위 | 경기 | gap 중앙값 | 스플릿 판정 | 비만장일치 판정 | 갈린 라운드 비율 | 언더독 승 |")
    out("|---|---:|---:|---:|---:|---:|---:|")
    for k, r in g.iterrows():
        out(f"| {k} | {int(r.n):,} | {r.gap_mid:.2f} | {100 * r.split_dec:.1f}% | {100 * r.nonunan:.1f}% | "
            f"{100 * r.split_round:.1f}% | {100 * r.underdog:.1f}% |")
    out()
    y = df.split_dec.astype(float).values
    a1 = auc(y, -df.gap.values)
    a2 = auc(df.nonunan_dec.astype(float).values, -df.gap.values)
    rho = stats.spearmanr(df.gap, df.split_round_share, nan_policy="omit")
    out(f"- 스플릿 판정 예측 AUC (작은 gap → 스플릿): **{a1:.3f}** / 비만장일치 판정 AUC {a2:.3f} "
        "(0.5 = 정보 없음)")
    out(f"- gap vs 갈린 라운드 비율 Spearman ρ = **{rho.statistic:.3f}** (p = {rho.pvalue:.2g}, n = {len(df):,})")
    q1, q5 = g.iloc[0], g.iloc[-1]
    out(f"- Q1(접전) 대비 Q5(일방) 스플릿 판정 비율: {100 * q1.split_dec:.1f}% vs {100 * q5.split_dec:.1f}% "
        f"→ **{q1.split_dec / max(q5.split_dec, 1e-9):.1f}배**")
    out()
    # 판정승 프롭
    have = df.p_dec_any > 0
    if have.sum() > 100:
        out("## 3. '판정승' 프롭 배당 — 판정으로 갈 확률의 시장 추정")
        out()
        d2 = df[have].copy()
        d2["dec_q"] = pd.qcut(d2.p_dec_any, 4, labels=["Q1", "Q2", "Q3", "Q4"])
        g2 = d2.groupby("dec_q", observed=True).agg(n=("gap", "size"), split_dec=("split_dec", "mean"),
                                                   split_round=("split_round_share", "mean"))
        out(f"- 프롭 보유 경기 {have.sum():,}건 (판정 경기의 {100 * have.mean():.1f}%)")
        out()
        out("| 판정승 프롭 내재확률 합 4분위 | 경기 | 스플릿 판정 | 갈린 라운드 비율 |")
        out("|---|---:|---:|---:|")
        for k, r in g2.iterrows():
            out(f"| {k} | {int(r.n):,} | {100 * r.split_dec:.1f}% | {100 * r.split_round:.1f}% |")
        out(f"- AUC(스플릿 판정) = {auc(d2.split_dec.astype(float).values, d2.p_dec_any.values):.3f}")
        out()
        out("> 주의: 이 프롭은 '판정까지 갈 확률'이지 '판정이 갈릴 확률'이 아니다. 이미 판정으로 끝난 경기 안에서는 "
            "정보가 약할 수 있다. bestfightodds에는 'wins by split/majority decision' 프롭이 따로 있다고 "
            "조사서(항목 7)에 나오나 이 파일에는 없다.")
        out()

    # 선별 시뮬레이션: 배당 gap 하위 x%를 5인 배정 대상으로 고르면 스플릿 판정의 몇 %를 커버하나
    out("## 4. 사전 선별의 커버리지 — gap 하위 x%를 고르면 스플릿 판정의 몇 %가 들어오나")
    out()
    d3 = df.sort_values("gap")
    cum_split = d3.split_dec.cumsum() / d3.split_dec.sum()
    cum_rounds = (d3.split_round_share * 1).cumsum() / d3.split_round_share.sum()
    out("| 선별 비율 (gap 하위) | 스플릿 판정 커버리지 | 갈린 라운드 커버리지 | 무작위 선별이면 |")
    out("|---|---:|---:|---:|")
    for frac in (0.1, 0.2, 0.3, 0.5):
        k = int(len(d3) * frac)
        out(f"| {100 * frac:.0f}% | {100 * cum_split.iloc[k - 1]:.1f}% | {100 * cum_rounds.iloc[k - 1]:.1f}% | {100 * frac:.0f}% |")
    out()
    out("> 커버리지가 선별 비율보다 얼마나 큰가가 '사전 선별 5인제'의 효율이다. "
        "무작위 선별 대비 이득이 1.5배 미만이면 배당 단독으로는 약하다.")
    out()

    out("## 5. 한계")
    out()
    out("- 배당의 시점(오픈/클로즈)·북메이커가 데이터셋에 명시돼 있지 않다 (**확인 안 됨**)")
    out("- 판정으로 끝난 경기만 본다. 피니시 경기는 '갈림'이 정의되지 않으므로 선별 규칙의 분모는 전체 경기여야 한다 — "
        "실전 배정 규칙 설계 시 피니시율도 함께 모형화해야 한다")
    out("- 성(last name) 매칭이라 동명이인·개명은 날짜로만 방어했다")

    # 결론을 맨 앞에 끼워 넣는다 (계산값으로 생성)
    gain20 = cum_split.iloc[int(len(d3) * 0.2) - 1] / 0.2
    concl = [
        "## 0. 결론",
        "",
        f"**배당은 접전을 약하게만 예측한다.** 스플릿 판정 AUC {a1:.3f}, gap 하위 20%를 골라도 스플릿 판정의 "
        f"{100 * cum_split.iloc[int(len(d3) * 0.2) - 1]:.1f}%만 들어온다(무작위 대비 {gain20:.2f}배). "
        f"신호는 주로 극단(gap 상위 20%, 압도적 우세)에서 스플릿이 {100 * q5.split_dec:.1f}%로 떨어지는 형태이고, "
        f"나머지 80% 구간은 {100 * g.iloc[1].split_dec:.0f}~{100 * q1.split_dec:.0f}%로 평평하다.",
        "",
        "따라서 **'배당 하위 x%에 5인 배정'이라는 사전 선별 규칙은 배당 단독으로는 성립하지 않는다.** "
        "쓸 수 있는 형태는 반대 방향이다 — 압도적 우세 경기(약 20%)를 3인으로 두고 나머지에 자원을 쓰는 '제외 규칙'. "
        "사전 예측기를 세우려면 선수 스타일·체급·과거 판정 이력 같은 변수를 배당에 더해야 하고, 그 예측력도 검증 전이다.",
        "",
    ]
    L[2:2] = concl
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text("\n".join(L) + "\n", encoding="utf-8")
        df.reset_index().to_csv(a.report.parent / "2_배당매칭_패널.csv", index=False)
        print(f"\n보고서 저장: {a.report}")


if __name__ == "__main__":
    main()
