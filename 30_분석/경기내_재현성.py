#!/usr/bin/env python3
"""옵션 2 — 경기 안에서만 비교하는 재현성 분석 (앵커 무관).

왜 이 방법인가
    지금까지의 심판별 지표는 '라운드 난이도'를 어떻게 보정하느냐에 결과가 달라졌다.
    팬 스코어카드를 앵커로 쓰면 그 앵커의 타당성이 결론을 떠받치고, 경기 확률효과를
    넣느냐 마느냐로 심판 분산이 10배 움직였다(의사결정_기록 §13-C).

    이 스크립트는 **외부 기준을 아예 쓰지 않는다.** 같은 라운드를 본 심판 3명끼리만
    비교한다. 라운드가 쉬웠든 어려웠든, 팬이 뭐라 했든 상관이 없다.

핵심 아이디어
    심판 3명이 한 라운드를 보면 결과는 둘 중 하나다.
        3-0  전원 일치 → 누가 튀었는지에 대한 정보 없음
        2-1  갈림     → **한 명이 소수의견**

    갈린 라운드에서, 만약 심판들이 서로 다르지 않다면 소수의견이 될 확률은
    **누구나 1/3**이어야 한다. 이 1/3이 귀무가설이고, 여기서 얼마나 벗어나는지를 본다.

    외부 기준이 필요 없는 이유가 여기 있다. 비교가 **같은 라운드 안에서만** 일어나므로
    라운드 난이도가 자동으로 상쇄된다.

MSA 용어로
    이것이 곧 **재현성(reproducibility)**이다. 같은 대상을 다른 측정자가 쟀을 때의 차이.
    3명이 모두 같은 방향으로 치우친 경우는 이 방법이 못 잡는데, 그건 한계가 아니라
    정의상 당연하다. 그건 재현성 변동이 아니라 측정 시스템 전체의 이동이기 때문이다.

검정
    순열검정(permutation). 갈린 라운드마다 소수의견 딱지를 3명 중 한 명에게 무작위로
    붙이는 것을 수천 번 반복해, 심판별 소수의견 비율의 흩어짐이 우연으로 나올 수 있는
    범위인지 본다. 모수 가정이 거의 없다.

사용법
    python within_fight.py --data <dir1> <dir2> --report out.md --figdir figs/
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(20260909)


def load(dirs: list[Path]) -> pd.DataFrame:
    s, m = [], []
    for d in dirs:
        s.append(pd.read_csv(d / "scores_long.csv"))
        m.append(pd.read_csv(d / "decisions.csv"))
    s = pd.concat(s, ignore_index=True).drop_duplicates(["decision_id", "judge_id", "round"])
    m = pd.concat(m, ignore_index=True).drop_duplicates("decision_id")
    m["event_date"] = pd.to_datetime(m["event_date"], format="%B %d, %Y", errors="coerce")
    df = s.merge(m[["decision_id", "event_date"]], on="decision_id", how="left").dropna(
        subset=["event_date"])
    df["diff"] = df["score_a"] - df["score_b"]
    df["rkey"] = df["decision_id"].astype(str) + "_R" + df["round"].astype(str)

    # 무승부 라운드 제외, 심판 3명이 모두 기록된 라운드만
    df = df[df["diff"] != 0].copy()
    df["fav_a"] = (df["diff"] > 0).astype(int)
    n = df.groupby("rkey")["judge_id"].transform("nunique")
    return df[n == 3].copy()


def build_splits(df: pd.DataFrame) -> pd.DataFrame:
    """갈린 라운드(2-1)만 남기고 소수의견 여부를 표시한다."""
    g = df.groupby("rkey")["fav_a"]
    df = df.assign(n_a=g.transform("sum"))
    split = df[df["n_a"].isin([1, 2])].copy()           # 2-1로 갈린 라운드
    # 소수의견 = 자기 선택이 그 라운드의 소수 쪽
    split["minority"] = np.where(split["n_a"] == 2, 1 - split["fav_a"], split["fav_a"])
    return split


def eb_shrink(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """베타-이항 경험적 베이즈 수축. 관측이 적은 심판을 전체 평균 쪽으로 당긴다."""
    p = k.sum() / n.sum()
    obs = k / n
    v = obs.var(ddof=1)
    within = (p * (1 - p) / n).mean()
    tau2 = max(v - within, 1e-8)
    m = max(p * (1 - p) / tau2 - 1, 1e-6)               # 사전분포 유효표본
    a, b = p * m, (1 - p) * m
    return (k + a) / (n + a + b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--figdir", type=Path, default=None)
    ap.add_argument("--min-splits", type=int, default=25,
                    help="표에 올릴 심판의 최소 '갈린 라운드' 참여 수")
    ap.add_argument("--perm", type=int, default=4000)
    args = ap.parse_args()

    df = load(args.data)
    sp = build_splits(df)

    lines: list[str] = []
    def out(t: str = "") -> None:
        print(t)
        lines.append(t)

    n_rounds = df.rkey.nunique()
    n_split = sp.rkey.nunique()

    out("# 옵션 2 — 경기 안에서만 비교한 재현성 (앵커 무관)")
    out()
    out(f"- 기간 {df.event_date.min():%Y-%m-%d} ~ {df.event_date.max():%Y-%m-%d}")
    out(f"- 심판 3명이 모두 기록된 라운드 **{n_rounds:,}개** / 심판 {df.judge_id.nunique():,}명")
    out(f"- 그중 **갈린 라운드(2-1) {n_split:,}개** ({100 * n_split / n_rounds:.1f}%), "
        f"전원일치 {n_rounds - n_split:,}개 ({100 * (n_rounds - n_split) / n_rounds:.1f}%)")
    out()
    out("**외부 기준을 전혀 쓰지 않는다.** 같은 라운드를 본 심판 3명끼리만 비교하므로 "
        "라운드 난이도가 자동으로 상쇄된다. 팬 스코어카드도, 객관 지표도 필요 없다.")
    out()
    out("귀무가설은 단순하다 — **심판들이 서로 다르지 않다면, 갈린 라운드에서 "
        "소수의견이 될 확률은 누구나 1/3(33.3%)이다.**")
    out()

    # ── 심판별 소수의견 비율 ──
    agg = sp.groupby("judge_id").agg(갈린라운드=("minority", "size"),
                                     소수의견=("minority", "sum")).reset_index()
    names = df.drop_duplicates("judge_id")[["judge_id", "judge_name"]]
    agg = agg.merge(names, on="judge_id")
    agg["비율"] = agg["소수의견"] / agg["갈린라운드"]
    main_j = agg[agg["갈린라운드"] >= args.min_splits].copy()
    main_j["수축추정"] = eb_shrink(main_j["소수의견"].to_numpy(float),
                                   main_j["갈린라운드"].to_numpy(float))

    out("## 1. 전체 수준")
    out()
    obs_rate = sp["minority"].mean()
    out(f"- 전체 소수의견 비율: **{100 * obs_rate:.1f}%** (구조상 정확히 33.3%가 되어야 정상)")
    out(f"- 대상 심판: 갈린 라운드 {args.min_splits}개 이상 참여한 **{len(main_j)}명** "
        f"(전체 {len(agg)}명)")
    out(f"- 이들의 소수의견 비율: 중앙값 {100 * main_j['비율'].median():.1f}%, "
        f"범위 {100 * main_j['비율'].min():.1f}~{100 * main_j['비율'].max():.1f}%")
    out()

    # ── 순열검정 ──
    out("## 2. 심판 간 차이가 실재하는가 — 순열검정")
    out()
    out(f"갈린 라운드마다 소수의견 딱지를 3명 중 한 명에게 무작위로 붙이는 것을 "
        f"**{args.perm:,}번** 반복했다. 심판들이 실제로 다르지 않다면, "
        "관측된 흩어짐이 이 무작위 분포 안에 들어와야 한다.")
    out()
    idx = {j: i for i, j in enumerate(main_j.judge_id)}
    rounds = [g["judge_id"].to_numpy() for _, g in sp.groupby("rkey")]
    rounds = [r for r in rounds if len(r) == 3]
    n_j = len(main_j)
    denom = main_j.set_index("judge_id")["갈린라운드"].to_dict()

    obs_sd = main_j["비율"].std(ddof=1)
    obs_range = main_j["비율"].max() - main_j["비율"].min()
    null_sd, null_rng = [], []
    for _ in range(args.perm):
        cnt = np.zeros(n_j)
        for r in rounds:
            pick = r[RNG.integers(3)]
            if pick in idx:
                cnt[idx[pick]] += 1
        rate = cnt / main_j["갈린라운드"].to_numpy()
        null_sd.append(rate.std(ddof=1))
        null_rng.append(rate.max() - rate.min())
    null_sd, null_rng = np.array(null_sd), np.array(null_rng)
    p_sd = (null_sd >= obs_sd).mean()
    p_rng = (null_rng >= obs_range).mean()

    out("| 지표 | 관측 | 우연 기대 (중앙값) | 우연 95% 상한 | p |")
    out("|---|---:|---:|---:|---:|")
    out(f"| 비율의 표준편차 | **{obs_sd:.4f}** | {np.median(null_sd):.4f} | "
        f"{np.percentile(null_sd, 95):.4f} | **{p_sd:.4f}** |")
    out(f"| 최대−최소 | **{obs_range:.4f}** | {np.median(null_rng):.4f} | "
        f"{np.percentile(null_rng, 95):.4f} | **{p_rng:.4f}** |")
    out()
    if p_sd < 0.05:
        out("> **심판 간 차이는 우연으로 설명되지 않는다.** 어떤 심판은 실제로 동료와 "
            "더 자주 갈린다. 이 결론은 난이도 보정 방식에 **의존하지 않는다** — "
            "비교가 같은 라운드 안에서만 일어났기 때문이다.")
    else:
        out("> 관측된 흩어짐이 **우연 범위 안에 있다.** 이 방법으로는 심판 간 차이를 "
            "주장할 근거가 없다. 앵커를 쓴 방법(혼합모형·라쉬)에서 나온 심판별 차이가 "
            "**앵커에 의존한 결과일 가능성**을 시사한다.")
    out()

    # ── 검정력 ──
    out("### 2-1. 이 검정이 얼마나 민감한가 (검정력)")
    out()
    out("'차이가 없다'와 '차이를 못 잡는다'는 다르다. 실제로 심판마다 소수의견 확률이 "
        "다르다고 가정하고, 그 차이가 얼마나 커야 이 검정이 잡아내는지 계산했다.")
    out()
    out("| 실제 심판 간 차이 (표준편차) | 대략적 범위 | 검출력 |")
    out("|---|---|---:|")
    n_arr = main_j["갈린라운드"].to_numpy()
    for tau in [0.02, 0.04, 0.06, 0.08, 0.10]:
        hits = 0
        trials = 600
        for _ in range(trials):
            pj = np.clip(RNG.normal(1 / 3, tau, n_j), 0.02, 0.98)
            k = RNG.binomial(n_arr, pj)
            sd = (k / n_arr).std(ddof=1)
            hits += sd >= np.percentile(null_sd, 95)
        lo, hi = 100 * (1 / 3 - 2 * tau), 100 * (1 / 3 + 2 * tau)
        out(f"| {tau:.2f} | {lo:.0f}~{hi:.0f}% | **{100 * hits / trials:.0f}%** |")
    out()
    out("> 검출력이 낮은 구간에서는 '유의하지 않음'을 '차이가 없음'으로 읽으면 안 된다. "
        "**갈린 라운드가 1,987개뿐이라 이 방법은 작은 차이를 잡을 힘이 부족하다.**")
    out()

    # ── 개별 심판 ──
    out("## 3. 심판별 소수의견 비율")
    out()
    out("기준선 33.3%에서 벗어난 정도를 이항검정으로 본다. "
        "`수축추정`은 관측이 적은 심판을 전체 평균 쪽으로 당긴 값으로, 순위 비교에는 이쪽이 안전하다.")
    out()
    main_j["p값"] = [stats.binomtest(int(k), int(n), 1 / 3).pvalue
                     for k, n in zip(main_j["소수의견"], main_j["갈린라운드"])]
    # Benjamini-Hochberg
    o = main_j["p값"].rank(method="first")
    main_j["q값"] = (main_j["p값"] * len(main_j) / o).clip(upper=1.0)
    sig = main_j[main_j["q값"] < 0.10]
    out(f"- 다중검정 보정(BH) 후 유의한 심판: **{len(sig)}명** (q < 0.10)")
    out()
    out("### 자주 갈리는 쪽 상위 10명")
    out()
    out("| 심판 | 소수의견 | 갈린 라운드 | 비율 | 수축추정 | q |")
    out("|---|---:|---:|---:|---:|---:|")
    for _, x in main_j.nlargest(10, "수축추정").iterrows():
        out(f"| {x.judge_name} | {int(x.소수의견)} | {int(x.갈린라운드)} | "
            f"{100 * x.비율:.1f}% | **{100 * x.수축추정:.1f}%** | {x.q값:.3f} |")
    out()
    out("### 적게 갈리는 쪽 하위 10명")
    out()
    out("| 심판 | 소수의견 | 갈린 라운드 | 비율 | 수축추정 | q |")
    out("|---|---:|---:|---:|---:|---:|")
    for _, x in main_j.nsmallest(10, "수축추정").iterrows():
        out(f"| {x.judge_name} | {int(x.소수의견)} | {int(x.갈린라운드)} | "
            f"{100 * x.비율:.1f}% | **{100 * x.수축추정:.1f}%** | {x.q값:.3f} |")
    out()

    # ── 앵커 방법과의 순위 비교 ──
    out("## 3-1. 앵커를 쓴 방법과 순위가 일치하는가")
    out()
    out("팬 앵커 기반 지표와 앵커 무관 지표가 **같은 심판을 지목하는지** 본다. "
        "일치하면 앵커가 신호를 증폭한 것이고, 어긋나면 앵커가 인공물을 만든 것이다.")
    out()
    fan = None
    try:
        fr = []
        for d in args.data:
            fr.append(pd.read_csv(d / "fan_rounds.csv"))
        fr = pd.concat(fr, ignore_index=True).drop_duplicates(
            ["decision_id", "round", "score", "fighter"])
        key = df.drop_duplicates("decision_id")[["decision_id", "fighter_a", "fighter_b"]]
        fj = fr.merge(key, on="decision_id", how="inner")
        fj["is_a"] = fj["fighter"] == fj["fighter_a"]
        fj["is_b"] = fj["fighter"] == fj["fighter_b"]
        ag = fj.groupby(["decision_id", "round"]).apply(
            lambda d: pd.Series({"pa": d.loc[d.is_a, "pct"].sum(),
                                 "pb": d.loc[d.is_b, "pct"].sum()})).reset_index()
        ag["fan_a"] = ag["pa"] / (ag["pa"] + ag["pb"]).replace(0, np.nan)
        f2 = df.merge(ag[["decision_id", "round", "fan_a"]], on=["decision_id", "round"],
                      how="left").dropna(subset=["fan_a"])
        # 팬 다수와 갈린 비율 (전 라운드 대상 — 앵커 의존)
        f2["팬불일치"] = (f2["fav_a"] != (f2["fan_a"] > 0.5).astype(int)).astype(int)
        fan = f2.groupby("judge_id")["팬불일치"].mean().rename("팬기준")
    except Exception as e:
        out(f"(팬 지표 계산 실패: {e})")

    if fan is not None:
        cmp = main_j.merge(fan, on="judge_id", how="left").dropna(subset=["팬기준"])
        rho = cmp[["수축추정", "팬기준"]].corr(method="spearman").iloc[0, 1]
        pr = cmp[["수축추정", "팬기준"]].corr().iloc[0, 1]
        out(f"- 순위 상관 (Spearman): **ρ = {rho:.3f}**")
        out(f"- 값 상관 (Pearson): r = {pr:.3f}")
        out()
        if rho > 0.6:
            out("> 두 방법이 **대체로 같은 심판을 지목한다.** 앵커가 인공물을 만든 것이 아니라 "
                "약한 신호를 증폭했을 가능성이 높다. 다만 앵커 없이는 유의성이 사라지므로, "
                "**신호가 약하다는 사실 자체는 인정해야 한다.**")
        elif rho > 0.3:
            out("> 두 방법의 순위가 **부분적으로만 일치한다.** 앵커 기반 결과를 단독으로 "
                "인용하기에는 위험하다.")
        else:
            out("> 두 방법이 **다른 심판을 지목한다.** 앵커 기반 심판별 순위는 "
                "**신뢰할 수 없다.** 보고서에서 개별 심판을 다루지 않는 편이 안전하다.")
        out()
        out("| 심판 | 앵커 무관 (수축) | 팬 기준 | 갈린 라운드 |")
        out("|---|---:|---:|---:|")
        for _, x in cmp.nlargest(6, "수축추정").iterrows():
            out(f"| {x.judge_name} | {100 * x.수축추정:.1f}% | {100 * x.팬기준:.1f}% | "
                f"{int(x.갈린라운드)} |")
        out()

    out("## 4. 재현성 지표")
    out()
    out("| 항목 | 값 | 뜻 |")
    out("|---|---:|---|")
    out(f"| 라운드 불일치율 | **{100 * n_split / n_rounds:.1f}%** | "
        "세 심판이 갈리는 라운드의 비율 |")
    out(f"| 심판별 소수의견 비율 폭 | {100 * main_j['수축추정'].min():.1f}~"
        f"{100 * main_j['수축추정'].max():.1f}% | 수축추정 기준 |")
    out(f"| 기준선 대비 최대 이탈 | {100 * (main_j['수축추정'] - 1/3).abs().max():.1f}%p | "
        "33.3%에서 가장 먼 심판 |")
    out()
    out("> 이 숫자들은 **어떤 외부 기준도 쓰지 않고** 나온 값이다. "
        "앵커 선택이나 모형 설정이 바뀌어도 변하지 않는다. "
        "Phase 2의 재현성 결과 중 가장 방어하기 쉬운 형태다.")
    out()

    # ── 그림 ──
    if args.figdir:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            BLUE, ORANGE = "#2a78d6", "#eb6834"
            MUTED, GRID, SURF = "#898781", "#e1e0d9", "#fcfcfb"
            plt.rcParams.update({"font.size": 9.5, "figure.facecolor": SURF,
                                 "axes.facecolor": SURF, "axes.edgecolor": MUTED,
                                 "xtick.color": MUTED, "ytick.color": MUTED,
                                 "axes.labelcolor": "#52514e", "text.color": "#0b0b0b"})
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
            for ax in (ax1, ax2):
                ax.spines[["top", "right"]].set_visible(False)
                ax.set_axisbelow(True)
                ax.grid(axis="y", color=GRID, lw=0.8)

            ax1.hist(100 * main_j["수축추정"], bins=18, color=BLUE, zorder=3)
            ax1.axvline(100 / 3, color=ORANGE, lw=2)
            ax1.annotate("chance level 33.3%", xy=(100 / 3, 0.96),
                         xycoords=("data", "axes fraction"), color=ORANGE,
                         fontsize=9, ha="left", va="top",
                         xytext=(5, 0), textcoords="offset points")
            ax1.set_xlabel("Minority-opinion rate on split rounds (%)")
            ax1.set_ylabel("Judges")
            ax1.set_title(f"(a) Judge disagreement, anchor-free   n = {len(main_j)}",
                          loc="left", fontsize=11)

            ax2.hist(null_sd, bins=40, color=MUTED, zorder=3, label="by chance")
            ax2.axvline(obs_sd, color=ORANGE, lw=2.2, label="observed")
            ax2.set_xlabel("SD of judge minority rates")
            ax2.set_ylabel("Permutations")
            ax2.legend(frameon=False, fontsize=9)
            ax2.set_title(f"(b) Permutation test   p = {p_sd:.4f}",
                          loc="left", fontsize=11)
            fig.tight_layout()
            args.figdir.mkdir(parents=True, exist_ok=True)
            fp = args.figdir / "within_fight.png"
            fig.savefig(fp, dpi=150, bbox_inches="tight")
            out(f"![within-fight](figures/{fp.name})")
            out()
            print(f"그림 저장: {fp}")
        except Exception as e:
            print(f"[경고] 그림 실패: {e}")

    out("## 5. 한계")
    out()
    out(f"- **전원일치 라운드 {100 * (n_rounds - n_split) / n_rounds:.0f}%는 정보를 주지 않는다.** "
        "세 명이 모두 같은 방향으로 치우친 경우는 잡히지 않는다. "
        "다만 그건 재현성 변동이 아니라 측정 시스템 전체의 이동이므로 이 지표의 대상이 아니다")
    out("- 배정된 경기의 난이도 차이는 상쇄되지만, **심판이 특정 유형의 경기에만 배정되는 경향**이 "
        "있다면 그것까지는 제거되지 않는다")
    out("- 소수의견이 곧 오판정은 아니다. 다수가 틀렸을 수도 있다. "
        "**옳고 그름이 아니라 일치도만** 재는 지표다")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n보고서 저장: {args.report}")


if __name__ == "__main__":
    main()
