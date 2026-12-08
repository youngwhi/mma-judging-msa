#!/usr/bin/env python3
"""2017년 규정 개정의 개입효과 검정 — 단절적 시계열 (ITS).

배경
    2016-08 ABC 개정(2017-01-01 시행)은 10-8 기준을 구체화하고 효과적 타격/그래플링의
    우선순위를 확립한 **대폭 개정**이다. 즉 "채점 기준을 명확히 하겠다"는 개입이
    실제로 집행된 자연실험이다.

    Phase 4에서 "기준을 명문화하면 재현성이 개선된다"고 제언하려면, 과거에 실제로
    그랬는지를 먼저 보여야 한다. 이 스크립트가 그 검증이다.

왜 단순 전후 비교가 아니라 ITS인가
    전후 평균만 비교하면 **개정 전부터 이미 있던 추세**를 개정 효과로 착각한다.
    ITS는 회귀식에 시간 추세를 함께 넣어 그걸 분리한다.

        y_t = β0 + β1·t + β2·post_t + β3·(t - T0)·post_t + ε_t

        β1 : 개정 이전의 기존 추세
        β2 : **수준 변화** — 개정 직후 값이 튀었는가
        β3 : **추세 변화** — 개정 이후 기울기가 달라졌는가

    분기별 시계열은 자기상관이 있으므로 Newey-West(HAC) 표준오차를 쓴다.

교란 통제
    1. 2025-08 개정(impact→damage)을 별도 더미로 넣어 2017 효과에 섞이지 않게 한다
    2. 심판 구성 변화가 개정 효과로 오인될 수 있으므로 **양 기간 공통 심판만**으로 재검정한다
    3. 가짜 개입 시점(placebo)을 여러 개 넣어, 아무 데서나 효과가 나오는 건 아닌지 본다

사용법
    python 개입검정_2017.py \
        --data 20_원본보관/데이터원본/mmadecisions_2014-2024 \
               20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --report 10_일자별/2026-09-09/개입검정_2017.md \
        --figdir 10_일자별/2026-09-09/figures
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

T_2017 = pd.Period("2017Q1", freq="Q")     # 2016-08 개정의 시행 시점
T_2025 = pd.Period("2025Q3", freq="Q")     # impact -> damage
PLACEBO = ["2015Q3", "2019Q1", "2022Q1"]   # 규정 개정이 없는 시점


# ── 데이터 ──────────────────────────────────────────────────────────────────


def load(dirs: list[Path]) -> pd.DataFrame:
    s, m = [], []
    for d in dirs:
        a = pd.read_csv(d / "scores_long.csv")
        b = pd.read_csv(d / "decisions.csv")
        s.append(a)
        m.append(b)
    s = pd.concat(s, ignore_index=True).drop_duplicates(
        subset=["decision_id", "judge_id", "round"])
    m = pd.concat(m, ignore_index=True).drop_duplicates("decision_id")
    m["event_date"] = pd.to_datetime(m["event_date"], format="%B %d, %Y", errors="coerce")
    df = s.merge(m[["decision_id", "event_date"]], on="decision_id", how="left")
    df = df.dropna(subset=["event_date"])
    df["quarter"] = df["event_date"].dt.to_period("Q")
    df["diff"] = df["score_a"] - df["score_b"]
    df["winner_code"] = np.sign(df["diff"])
    df["rkey"] = df["decision_id"].astype(str) + "_R" + df["round"].astype(str)

    # 심판 3명이 다 채워진 라운드만 남긴다(원본 결측 59건 대응, 품질점검 A절 방침)
    n = df.groupby("rkey").judge_id.transform("nunique")
    df["balanced"] = n == 3
    return df


# ── 지표 ────────────────────────────────────────────────────────────────────


def fleiss(sub: pd.DataFrame) -> float:
    tab = (sub.pivot_table(index="rkey", columns="winner_code",
                           values="judge_id", aggfunc="count").fillna(0).to_numpy())
    tab = tab[tab.sum(axis=1) == 3]
    if len(tab) < 10:
        return np.nan
    N = len(tab)
    P_i = ((tab ** 2).sum(axis=1) - 3) / 6
    p_j = tab.sum(axis=0) / (N * 3)
    P_e = (p_j ** 2).sum()
    return (P_i.mean() - P_e) / (1 - P_e) if P_e < 1 else np.nan


def pct_grr(sub: pd.DataFrame) -> float:
    g = sub.groupby("rkey")["diff"]
    means = g.mean()
    if len(means) < 10:
        return np.nan
    grand = sub["diff"].mean()
    N = len(means)
    ms_b = 3 * ((means - grand) ** 2).sum() / (N - 1)
    ms_w = ((sub["diff"] - sub.rkey.map(means)) ** 2).sum() / (N * 2)
    vw, vp = ms_w, max((ms_b - ms_w) / 3, 0.0)
    return 100 * np.sqrt(vw) / np.sqrt(vw + vp) if vw + vp > 0 else np.nan


def quarterly(df: pd.DataFrame) -> pd.DataFrame:
    bal = df[df.balanced]
    rows = []
    for q, g in bal.groupby("quarter"):
        u = g.groupby("rkey").winner_code.nunique()
        tot = g.groupby(["decision_id", "judge_id"])["diff"].sum().reset_index()
        tot["w"] = np.sign(tot["diff"])
        sp = tot.groupby("decision_id").w.nunique()
        rows.append({
            "quarter": q,
            "만장일치율": (u == 1).mean(),
            "Fleiss_Kappa": fleiss(g),
            "PctGRR": pct_grr(g),
            "스플릿비율": (sp > 1).mean(),
            "n_rounds": g.rkey.nunique(),
            "n_fights": g.decision_id.nunique(),
            "n_judges": g.judge_id.nunique(),
        })
    return pd.DataFrame(rows).sort_values("quarter").reset_index(drop=True)


# ── ITS 회귀 ────────────────────────────────────────────────────────────────


def its(ts: pd.DataFrame, metric: str, t0=T_2017, extra=(T_2025,)) -> dict | None:
    d = ts.dropna(subset=[metric]).copy()
    if len(d) < 12:
        return None
    d["t"] = np.arange(len(d))
    q = d["quarter"]
    d["post"] = (q >= t0).astype(int)
    d["t_post"] = np.where(d["post"] == 1,
                           [(x - t0).n for x in q], 0)
    X = ["t", "post", "t_post"]
    for i, e in enumerate(extra):
        col = f"post{i+2}"
        d[col] = (q >= e).astype(int)
        X.append(col)
    Xm = sm.add_constant(d[X])
    lag = max(1, int(len(d) ** 0.25))
    fit = sm.OLS(d[metric], Xm).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return {
        "n": len(d),
        "기존추세(β1)": (fit.params["t"], fit.pvalues["t"]),
        "수준변화(β2)": (fit.params["post"], fit.pvalues["post"]),
        "추세변화(β3)": (fit.params["t_post"], fit.pvalues["t_post"]),
        "r2": fit.rsquared,
        "fit": fit,
    }


def fmt(v: tuple[float, float], scale: float = 1.0) -> str:
    est, p = v
    star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    return f"{est * scale:+.4f}{star} (p={p:.3f})"


# ── 실행 ────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--figdir", type=Path, default=None)
    args = ap.parse_args()

    df = load(args.data)
    ts = quarterly(df)

    lines: list[str] = []
    def out(t: str = "") -> None:
        print(t)
        lines.append(t)

    METRICS = ["만장일치율", "Fleiss_Kappa", "PctGRR", "스플릿비율"]
    DIRECTION = {"만장일치율": "높을수록 좋음", "Fleiss_Kappa": "높을수록 좋음",
                 "PctGRR": "**낮을수록** 좋음", "스플릿비율": "**낮을수록** 좋음"}

    out("# 2017년 규정 개정의 개입효과 검정")
    out()
    out(f"- 개입 시점: **2017Q1** (2016-08 ABC 개정, 2017-01-01 시행)")
    out(f"- 시계열: **{ts.quarter.min()} ~ {ts.quarter.max()}** ({len(ts)}분기)")
    out(f"- 기저선: 개정 전 {int((ts.quarter < T_2017).sum())}분기 / "
        f"개정 후 {int((ts.quarter >= T_2017).sum())}분기")
    out(f"- 표본: 판정 {df[df.balanced].decision_id.nunique():,}건 / "
        f"판정 라운드 {df[df.balanced].rkey.nunique():,} / "
        f"심판×라운드 {int(df.balanced.sum()):,}행")
    out()
    out("심판 3명이 모두 기록된 라운드만 사용했다(원본 결측 대응). "
        "2025-08 개정은 별도 더미로 통제해 2017 효과에 섞이지 않게 했다.")
    out()

    # ── 주 분석 ──
    out("## 1. 단절적 시계열 회귀")
    out()
    out("계수 해석: **수준변화(β2)** = 개정 직후 값이 튀었는가, "
        "**추세변화(β3)** = 개정 이후 분기당 기울기가 달라졌는가. "
        "별표는 `*` p<0.10, `**` p<0.05, `***` p<0.01.")
    out()
    out("| 지표 | 방향 | 기존추세(β1) | 수준변화(β2) | 추세변화(β3) | R² |")
    out("|---|---|---|---|---|---:|")
    results = {}
    for mkey in METRICS:
        r = its(ts, mkey)
        results[mkey] = r
        if r is None:
            out(f"| {mkey} | — | 표본 부족 | | | |")
            continue
        out(f"| {mkey} | {DIRECTION[mkey]} | {fmt(r['기존추세(β1)'])} | "
            f"{fmt(r['수준변화(β2)'])} | {fmt(r['추세변화(β3)'])} | {r['r2']:.3f} |")
    out()

    sig = [m for m, r in results.items() if r and
           (r["수준변화(β2)"][1] < 0.05 or r["추세변화(β3)"][1] < 0.05)]
    if sig:
        out(f"**유의한 변화가 관측된 지표: {', '.join(sig)}**")
    else:
        out("**어느 지표에서도 개정에 기인한 유의한 변화가 관측되지 않았다.**")
    out()

    # ── 기간 평균 (참고) ──
    out("## 2. 참고 — 기간별 평균")
    out()
    pre = ts[ts.quarter < T_2017]
    post = ts[(ts.quarter >= T_2017) & (ts.quarter < T_2025)]
    post2 = ts[ts.quarter >= T_2025]
    out("| 지표 | 2014~2016 | 2017~2025Q2 | 2025Q3~ |")
    out("|---|---:|---:|---:|")
    for mkey in METRICS:
        out(f"| {mkey} | {pre[mkey].mean():.4f} | {post[mkey].mean():.4f} | "
            f"{post2[mkey].mean():.4f} |")
    out()
    out("> 평균만 보면 차이가 있어 보여도, 기존 추세를 빼면 남지 않을 수 있다. "
        "위 회귀가 그것을 분리한 결과다.")
    out()

    # ── 공통 심판 재검정 ──
    out("## 3. 교란 통제 — 공통 심판만")
    out()
    pre_j = set(df[(df.quarter < T_2017) & df.balanced].judge_id)
    post_j = set(df[(df.quarter >= T_2017) & df.balanced].judge_id)
    common = pre_j & post_j
    out(f"- 개정 전 심판 {len(pre_j)}명 / 개정 후 {len(post_j)}명 / "
        f"**양 기간 공통 {len(common)}명**")
    sub = df[df.judge_id.isin(common)]
    ts_c = quarterly(sub)
    out(f"- 공통 심판만 남긴 표본: 판정 라운드 {sub[sub.balanced].rkey.nunique():,}")
    out()
    out("심판이 물갈이되면 그 자체로 지표가 변한다. 개정 효과와 구별하려면 "
        "**양 기간에 모두 일한 심판만**으로 다시 봐야 한다.")
    out()
    out("| 지표 | 수준변화(β2) | 추세변화(β3) |")
    out("|---|---|---|")
    for mkey in METRICS:
        r = its(ts_c, mkey)
        if r is None:
            out(f"| {mkey} | 표본 부족 | |")
            continue
        out(f"| {mkey} | {fmt(r['수준변화(β2)'])} | {fmt(r['추세변화(β3)'])} |")
    out()

    # ── Placebo ──
    out("## 4. 위약 검정 (placebo)")
    out()
    out("규정 개정이 **없었던** 시점을 가짜 개입으로 넣어본다. "
        "여기서도 유의한 효과가 나온다면 그 방법은 아무 데서나 효과를 만들어내는 것이므로 "
        "2017 결과도 믿을 수 없다.")
    out()
    out("| 가짜 개입 시점 | " + " | ".join(METRICS) + " |")
    out("|---|" + "---|" * len(METRICS))
    n_placebo_sig = 0
    for pl in PLACEBO:
        t0 = pd.Period(pl, freq="Q")
        cells = []
        for mkey in METRICS:
            r = its(ts, mkey, t0=t0, extra=(T_2017, T_2025))
            if r:
                cells.append(fmt(r["수준변화(β2)"]))
                if r["수준변화(β2)"][1] < 0.05:
                    n_placebo_sig += 1
            else:
                cells.append("—")
        out(f"| {pl} | " + " | ".join(cells) + " |")
    out()
    n_cells = len(PLACEBO) * len(METRICS)
    out(f"**위약 검정 결과: {n_cells}칸 중 {n_placebo_sig}칸에서 p<0.05.** "
        f"우연이라면 약 {0.05 * n_cells:.1f}칸이 기대된다.")
    out()
    if n_placebo_sig > 0.05 * n_cells * 2:
        out("> ### 이 결과를 어떻게 읽어야 하는가")
        out(">")
        out("> **규정 개정이 없었던 시점에서도 같은 크기의 '유의한 수준 변화'가 나온다.**")
        out("> 이는 이 분석 설계가 실제 개입이 아니라 **시계열의 통상적인 흔들림을 잡아내고 있다**는 뜻이다.")
        out(">")
        out("> 따라서 위 1절과 3절에서 나온 2017 관련 계수도 **개정의 효과로 해석할 수 없다.**")
        out("> 특히 3절(공통 심판)의 강한 결과를 개정 효과로 보고하면 잘못된 주장이 된다.")
        out(">")
        out("> 분기별 지표는 완만하게 좋아지는 추세를 보이지만(2절 평균 참조), "
            "그 개선을 특정 개정 시점에 귀속시킬 근거는 현재 방법으로 확보되지 않았다.")
        out()

    # ── 표본 규모 ──
    out("## 5. 분기별 표본")
    out()
    out(f"- 분기당 판정 라운드: 중앙값 {ts.n_rounds.median():.0f} "
        f"(최소 {ts.n_rounds.min()}, 최대 {ts.n_rounds.max()})")
    out(f"- 분기당 경기: 중앙값 {ts.n_fights.median():.0f}")
    thin = ts[ts.n_rounds < 100]
    if len(thin):
        out(f"- 라운드 100건 미만 분기: {len(thin)}개 "
            f"({', '.join(str(q) for q in thin.quarter)}) — 지표가 불안정할 수 있음")
    out()

    # ── 그림 ──
    if args.figdir:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            BLUE, ORANGE = "#2a78d6", "#eb6834"
            INK2, MUTED, GRID, SURF = "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
            plt.rcParams.update({"font.size": 9.5, "figure.facecolor": SURF,
                                 "axes.facecolor": SURF, "text.color": "#0b0b0b",
                                 "axes.labelcolor": INK2, "xtick.color": MUTED,
                                 "ytick.color": MUTED, "axes.edgecolor": MUTED})
            fig, axes = plt.subplots(2, 2, figsize=(12.5, 7))
            x = np.arange(len(ts))
            i0 = int((ts.quarter < T_2017).sum())
            i1 = int((ts.quarter < T_2025).sum())
            titles = {"만장일치율": "Unanimity rate", "Fleiss_Kappa": "Fleiss' Kappa",
                      "PctGRR": "%GRR", "스플릿비율": "Split decision rate"}
            for ax, mkey in zip(axes.ravel(), METRICS):
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(axis="y", color=GRID, lw=0.8)
                ax.set_axisbelow(True)
                ax.plot(x, ts[mkey], "o-", color=BLUE, ms=3.5, lw=1.2, alpha=0.85)
                ax.axvline(i0 - 0.5, color=ORANGE, lw=2)
                ax.axvline(i1 - 0.5, color=MUTED, lw=1.2, ls="--")
                # 구간별 추세선
                for lo, hi in [(0, i0), (i0, i1), (i1, len(ts))]:
                    seg = ts[mkey].iloc[lo:hi].dropna()
                    if len(seg) > 2:
                        xi = np.arange(lo, hi)[: len(seg)]
                        b = np.polyfit(xi, seg.values, 1)
                        ax.plot(xi, np.polyval(b, xi), color=ORANGE, lw=1.6)
                ax.set_title(titles[mkey], loc="left", fontsize=11)
                tick = list(range(0, len(ts), 8))
                ax.set_xticks(tick)
                ax.set_xticklabels([str(ts.quarter.iloc[i]) for i in tick], fontsize=8)
            for ax in axes.ravel():
                ax.annotate("2017 rule change", xy=(i0 - 0.5, 1.005),
                            xycoords=("data", "axes fraction"), color=ORANGE,
                            fontsize=8.5, ha="center", va="bottom")
                ax.annotate("2025", xy=(i1 - 0.5, 1.005),
                            xycoords=("data", "axes fraction"), color=MUTED,
                            fontsize=8.5, ha="center", va="bottom")
            fig.suptitle("Interrupted time series — quarterly measurement-system metrics",
                         x=0.008, ha="left", fontsize=12.5)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            args.figdir.mkdir(parents=True, exist_ok=True)
            fp = args.figdir / "its_2017.png"
            fig.savefig(fp, dpi=150, bbox_inches="tight")
            out(f"![ITS](figures/{fp.name})")
            out()
            print(f"그림 저장: {fp}")
        except Exception as e:  # 그림 실패가 분석을 막지 않게 한다
            print(f"[경고] 그림 생성 실패: {e}")

    out("## 6. 한계")
    out()
    out("- 분기 단위 집계라 분기 내 변동은 보이지 않는다")
    out("- 심판 배정이 무작위가 아니다. 공통 심판 재검정으로 일부 통제했으나 "
        "대회 등급·개최지 구성 변화는 통제하지 못했다")
    out("- 2017 개정과 동시에 일어난 다른 변화(선수풀 변화, 경기 양상 변화)와 "
        "완전히 분리되지 않는다. 개정 자체의 순효과로 단정하지 말 것")
    out("- %GRR은 적률법 일원배치 추정이다. 심판 엄격도와 잡음이 분리되지 않은 값이며, "
        "REML 혼합모형이 Phase 2의 정식 추정이다")
    out()
    out("## 7. 이 설계를 고치려면")
    out()
    out("위약 검정이 실패했다면 원인은 대체로 셋 중 하나다.")
    out()
    out("1. **집계 단위가 정보를 버린다.** 분기 평균으로 뭉치면 51개 점만 남는다. "
        "라운드 단위 데이터 27,081행을 그대로 쓰고 심판을 확률효과로 두는 혼합모형이면 "
        "검정력이 크게 올라가고 심판 구성도 모형 안에서 통제된다.")
    out("2. **계열 구조를 제대로 모형화하지 않았다.** 지표 시계열이 단위근에 가까우면 "
        "임의 시점의 수준 더미가 유의하게 나온다. ARIMA 오차항을 쓰거나 차분한 뒤 "
        "검정하는 것이 ITS의 정석이다.")
    out("3. **통제하지 않은 구성 변화.** 대회 등급(넘버드 이벤트 vs Fight Night), 개최지, "
        "5라운드 경기 비율이 시기에 따라 달라진다. 공변량으로 넣어야 한다.")
    out()
    out("**권고**: 개정 효과 주장은 Phase 2의 혼합모형 위에서 다시 세운다. "
        "지금 단계에서는 '개선 추세는 있으나 특정 개정에 귀속할 근거는 없다'까지만 말한다.")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n보고서 저장: {args.report}")


if __name__ == "__main__":
    main()
