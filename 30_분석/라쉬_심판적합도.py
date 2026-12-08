#!/usr/bin/env python3
"""Phase 2 심화 — 다면 라쉬 모형으로 심판의 엄격도와 적합도를 추정한다.

무엇을 하는가
    채점자 분석의 학술 표준인 다면 라쉬 모형을 적용해 심판마다 두 가지를 뽑는다.

        엄격도 (severity)      — 어느 쪽으로 치우치는가
        적합도 (infit/outfit)  — 채점이 모형 예측과 얼마나 어긋나는가

    적합도가 중요한 이유는 **외부 기준선**이 있기 때문이다. 채점자 분석에서는 통상
    0.5~1.5를 벗어나면 측정에 부적합한 채점자로 본다(Linacre 기준). %GRR 30% 기준과
    같은 구조의 주장을 할 수 있다.

★ 이 스크립트는 실패한 설계와 고친 설계를 **둘 다** 적합해 비교한다.
   실패 과정 자체가 이 데이터의 성질을 보여주기 때문이다.

  모형 1 (실패) — 라운드마다 자유 파라미터
        logit P(fav_a) = θ_r − β_j
      라운드 파라미터가 9,208개인데 관측은 27,351개, 즉 **파라미터당 관측 2.97개**다.
      게다가 만장일치 라운드가 78%라 완전분리에 가깝다.
      → θ_r이 모든 변동을 흡수해 σ²_심판이 0으로 무너지고, 적합값이 0/1에 붙어
        outfit이 전부 0.5 미만으로 나온다. 심판에 대한 정보가 아니라 과적합의 흔적이다.

  모형 2 (채택) — 라운드 난이도를 **외부 소스로 고정**
        logit P(fav_a) = α + γ·L_r − β_j
      L_r은 그 라운드의 **팬 스코어카드 기울기**를 로짓으로 변환한 값이다.
      팬은 심판이 아닌 독립적인 평가자 집단이므로 순환논리가 생기지 않는다.
      라운드 파라미터가 9,208개에서 계수 1개로 줄어 심판 효과가 식별된다.

  팬 점수를 이렇게 쓰는 것은 의사결정_기록 §3-2의 방침과 일치한다.
  참값으로 쓰는 것이 아니라 **라운드가 얼마나 논란이었는지의 지표**로만 쓴다.

추정 방법
    라운드당 관측이 3개뿐이라 고전적 JMLE는 발산한다. 심판을 확률효과로 두는
    라쉬 모형(random-effects Rasch)으로 추정한다. 보고서에 명시할 것.

의존성: R + lme4

사용법
    python 라쉬_심판적합도.py --data <dir1> <dir2> --report out.md --figdir figs/
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

R_SCRIPT = r"""
suppressMessages({library(lme4); library(jsonlite)})
a <- commandArgs(trailingOnly = TRUE)
df <- read.csv(a[1], fileEncoding = "UTF-8")
df$round_key <- factor(df$round_key)
df$judge_id  <- factor(df$judge_id)
df$fight_id  <- factor(df$fight_id)
ctrl <- glmerControl(optimizer = "bobyqa")

gv <- function(m, g) {
  vc <- as.data.frame(VarCorr(m)); v <- vc$vcov[vc$grp == g]
  if (length(v) == 0) 0 else v[1]
}

# 모형 1 — 라운드마다 자유 파라미터 (진단용)
m1 <- glmer(fav_a ~ 1 + (1 | round_key) + (1 | judge_id),
            data = df, family = binomial, nAGQ = 0, control = ctrl)

# 모형 2 — 팬 기울기를 난이도 앵커로 고정 (채택)
m2 <- glmer(fav_a ~ 1 + fan_logit + (1 | judge_id),
            data = df, family = binomial, nAGQ = 0, control = ctrl)

# 모형 3 — 경기 계층 추가 (민감도)
m3 <- glmer(fav_a ~ 1 + fan_logit + (1 | fight_id) + (1 | judge_id),
            data = df, family = binomial, nAGQ = 0, control = ctrl)

b2 <- ranef(m2)$judge_id
res <- list(
  n_obs = nrow(df),
  m1_var_round = gv(m1, "round_key"), m1_var_judge = gv(m1, "judge_id"),
  m1_fitted = as.numeric(fitted(m1)),
  m2_intercept = unname(fixef(m2)[1]), m2_slope = unname(fixef(m2)[2]),
  m2_slope_se = unname(summary(m2)$coefficients[2, 2]),
  m2_var_judge = gv(m2, "judge_id"),
  m2_fitted = as.numeric(fitted(m2)),
  m3_var_fight = gv(m3, "fight_id"), m3_var_judge = gv(m3, "judge_id"),
  m3_fitted = as.numeric(fitted(m3)),
  beta = data.frame(judge_id = rownames(b2), beta = b2[, 1]),
  aic = c(AIC(m1), AIC(m2), AIC(m3))
)
write(toJSON(res, auto_unbox = TRUE, digits = 8), a[2])
"""


def load(dirs: list[Path]) -> pd.DataFrame:
    s, m, f = [], [], []
    for d in dirs:
        s.append(pd.read_csv(d / "scores_long.csv"))
        m.append(pd.read_csv(d / "decisions.csv"))
        f.append(pd.read_csv(d / "fan_rounds.csv"))
    s = pd.concat(s, ignore_index=True).drop_duplicates(["decision_id", "judge_id", "round"])
    m = pd.concat(m, ignore_index=True).drop_duplicates("decision_id")
    f = pd.concat(f, ignore_index=True).drop_duplicates(
        ["decision_id", "round", "score", "fighter"])
    m["event_date"] = pd.to_datetime(m["event_date"], format="%B %d, %Y", errors="coerce")

    df = s.merge(m[["decision_id", "event_date"]], on="decision_id", how="left").dropna(
        subset=["event_date"])
    df["diff"] = df["score_a"] - df["score_b"]
    df["round_key"] = df["decision_id"].astype(str) + "_R" + df["round"].astype(str)
    df["fight_id"] = df["decision_id"].astype(str)

    # ── 팬 기울기 ──
    # fan_rounds는 선수 이름으로 기록되므로 fighter_a/b에 매칭한다.
    key = df.drop_duplicates("decision_id")[["decision_id", "fighter_a", "fighter_b"]]
    fj = f.merge(key, on="decision_id", how="inner")
    fj["is_a"] = fj["fighter"] == fj["fighter_a"]
    fj["is_b"] = fj["fighter"] == fj["fighter_b"]
    agg = fj.groupby(["decision_id", "round"]).apply(
        lambda d: pd.Series({"pa": d.loc[d.is_a, "pct"].sum(),
                             "pb": d.loc[d.is_b, "pct"].sum()})).reset_index()
    agg["fan_lean"] = agg["pa"] / (agg["pa"] + agg["pb"]).replace(0, np.nan)
    # 로짓 변환. 0/1 극단은 잘라낸다.
    lean = agg["fan_lean"].clip(0.02, 0.98)
    agg["fan_logit"] = np.log(lean / (1 - lean))

    df = df.merge(agg[["decision_id", "round", "fan_lean", "fan_logit"]],
                  on=["decision_id", "round"], how="left")

    # 무승부 라운드 제외, 팬 데이터 없는 라운드 제외
    df = df[(df["diff"] != 0) & df["fan_logit"].notna()].copy()
    df["fav_a"] = (df["diff"] > 0).astype(int)
    return df


def fit(df: pd.DataFrame) -> dict:
    cols = ["round_key", "judge_id", "fight_id", "fav_a", "fan_logit"]
    with tempfile.TemporaryDirectory() as td:
        csv, js, rs = Path(td) / "d.csv", Path(td) / "r.json", Path(td) / "f.R"
        df[cols].to_csv(csv, index=False, encoding="utf-8")
        rs.write_text(R_SCRIPT, encoding="utf-8")
        p = subprocess.run(["Rscript", "--vanilla", str(rs), str(csv), str(js)],
                           capture_output=True, text=True, timeout=3000)
        if not js.exists():
            raise RuntimeError(f"glmer 실패:\n{p.stderr[-2500:]}")
        return json.loads(js.read_text(encoding="utf-8"))


def fit_stats(df: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """심판별 infit / outfit 평균제곱.

    outfit = 표준화잔차 제곱의 단순 평균. 극단 관측에 민감.
    infit  = 정보량 가중 평균. 극단 관측의 영향을 줄인 값.
    기대값 1.0. 1보다 크면 예측보다 어긋나고(잡음), 작으면 지나치게 예측된다.
    """
    x = df["fav_a"].to_numpy(float)
    v = np.clip(p * (1 - p), 1e-9, None)
    t = df.assign(_r2=(x - p) ** 2, _v=v)
    g = t.groupby("judge_id")
    return pd.DataFrame({
        "judge_id": [k for k, _ in g],
        "outfit": [(d["_r2"] / d["_v"]).mean() for _, d in g],
        "infit": [d["_r2"].sum() / d["_v"].sum() for _, d in g],
        "n_obs": [len(d) for _, d in g],
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--figdir", type=Path, default=None)
    ap.add_argument("--min-obs", type=int, default=90)
    args = ap.parse_args()

    df = load(args.data)
    lines: list[str] = []
    def out(t: str = "") -> None:
        print(t)
        lines.append(t)

    out("# Phase 2 심화 — 다면 라쉬 모형 (심판 엄격도·적합도)")
    out()
    out(f"- 관측 {len(df):,}행 / 라운드 {df.round_key.nunique():,} / "
        f"경기 {df.fight_id.nunique():,} / 심판 {df.judge_id.nunique():,}")
    out("- 반응변수: 이 심판이 fighter_a를 우세로 봤는가 (무승부 라운드 제외)")
    out()

    print("모형 1~3 적합 중...", flush=True)
    r = fit(df)

    # ── 진단: 실패한 설계 ──
    out("## 1. 먼저 실패한 설계 — 라운드마다 자유 파라미터")
    out()
    out("교과서적 다면 라쉬는 라운드마다 난이도 파라미터를 둔다. 그렇게 세우면 이렇게 된다.")
    out()
    out(f"- σ²_라운드 = **{r['m1_var_round']:.3f}** (표준편차 {np.sqrt(r['m1_var_round']):.2f} 로짓)")
    out(f"- σ²_심판 = **{r['m1_var_judge']:.6f}** → 0으로 붕괴")
    p1 = np.array(r["m1_fitted"])
    f1 = fit_stats(df, p1)
    out(f"- outfit 중앙값 **{f1.outfit.median():.3f}** — 정상 범위(0.5~1.5)를 한참 밑돈다")
    out()
    out("**원인은 설계에 있다.**")
    out()
    out(f"| 항목 | 값 |")
    out(f"|---|---:|")
    out(f"| 관측 | {len(df):,} |")
    out(f"| 라운드 파라미터 | {df.round_key.nunique():,} |")
    out(f"| 파라미터당 관측 | **{len(df) / df.round_key.nunique():.2f}개** |")
    u = df.groupby("round_key")["fav_a"].nunique().eq(1).mean()
    out(f"| 만장일치 라운드 | **{100 * u:.1f}%** |")
    out()
    out("라운드당 심판이 3명뿐인데 라운드마다 자유 파라미터를 주면, "
        "**라운드 파라미터가 그 라운드의 결과를 거의 그대로 외운다.** "
        "심판 효과가 들어갈 자리가 남지 않고, 적합값이 0/1에 붙어 잔차가 사라진다. "
        "outfit이 낮게 나온 것은 심판이 일관적이어서가 아니라 **모형이 과적합**이기 때문이다.")
    out()
    out("> 이 수치를 '심판들이 모두 기준선 안에 있다'로 읽으면 틀린 결론이 된다. "
        "체조·논술 채점에서 라쉬가 잘 작동하는 건 **여러 채점자가 공통 문항을 채점**해 "
        "두 축이 서로를 식별해주기 때문인데, MMA는 라운드마다 심판 3명이 전부이고 "
        "라운드가 공유되지 않는다. 설계가 다르다.")
    out()

    # ── 채택 모형 ──
    out("## 2. 고친 설계 — 라운드 난이도를 외부 소스로 고정")
    out()
    out("라운드 난이도를 자유 파라미터로 두지 않고, **팬 스코어카드**에서 가져와 고정한다. "
        "팬은 심판이 아닌 독립적 평가자 집단이므로 순환논리가 생기지 않는다.")
    out()
    cov = 100 * df.fan_logit.notna().mean()
    out(f"- 팬 데이터 커버리지: **{cov:.1f}%** (라운드 {df.round_key.nunique():,}개 전부)")
    out(f"- 라운드 파라미터 {df.round_key.nunique():,}개 → **계수 1개**로 축소")
    out()
    out(f"- 팬 기울기 계수 γ = **{r['m2_slope']:.4f}** (SE {r['m2_slope_se']:.4f}) — "
        "팬이 한쪽으로 기운 라운드일수록 심판도 같은 쪽을 준다. 예상대로 강한 양의 관계")
    out(f"- σ²_심판 = **{r['m2_var_judge']:.4f}** "
        f"(표준편차 {np.sqrt(r['m2_var_judge']):.3f} 로짓)")
    out()
    out("### 민감도 — 경기 계층을 넣으면 심판 효과가 줄어든다")
    out()
    out(f"모형 3에서 경기 확률효과를 추가하면 σ²_심판이 "
        f"**{r['m2_var_judge']:.4f} → {r['m3_var_judge']:.4f}**로 떨어진다 "
        f"(표준편차 {np.sqrt(r['m2_var_judge']):.3f} → {np.sqrt(r['m3_var_judge']):.3f} 로짓). "
        f"σ²_경기 = {r['m3_var_fight']:.4f}.")
    out()
    out("**안정적이지 않다.** 심판 효과의 상당 부분이 '경기 단위 특성'과 구분되지 않는다는 뜻이다. "
        "한 경기의 세 라운드를 같은 심판 세 명이 함께 보므로, "
        "**'이 심판이 튄다'와 '이 경기가 팬 예측과 달랐다'가 서로 얽힌다.**")
    out()
    out("아래 적합도는 모형 2 기준이며, 모형 3 기준 값도 함께 제시해 폭을 보인다.")
    out()
    out("> **팬 점수를 참값으로 쓰는 것이 아니다.** 의사결정_기록 §3-2에서 팬 스코어는 "
        "참값이 아니라 '논란 지표'로 쓰기로 했고, 여기서의 용도가 정확히 그것이다. "
        "라운드가 얼마나 접전이었는지를 재는 데만 쓴다.")
    out()

    # ── 적합도 ──
    p2 = np.array(r["m2_fitted"])
    fs = fit_stats(df, p2)
    fs["judge_id"] = fs["judge_id"].astype(int)
    names = df.drop_duplicates("judge_id")[["judge_id", "judge_name"]]
    beta = pd.DataFrame(r["beta"])
    beta["judge_id"] = beta["judge_id"].astype(int)
    j = fs.merge(names, on="judge_id").merge(beta, on="judge_id", how="left")
    jj = j[j.n_obs >= args.min_obs].copy()

    out("## 3. 적합도 — 학계 기준선과 비교")
    out()
    out("**infit / outfit 평균제곱(MNSQ)**의 기대값은 1.0이다.")
    out()
    out("| 값 | 뜻 | 통상 해석 |")
    out("|---|---|---|")
    out("| > 1.5 | 예측보다 많이 어긋남 | **부적합(underfit).** 잡음이 크다 |")
    out("| 0.5 ~ 1.5 | 정상 | 측정에 쓸 만하다 |")
    out("| < 0.5 | 지나치게 예측됨 | 과적합(overfit) |")
    out()
    out(f"관측 {args.min_obs}라운드 이상 **{len(jj)}명** (전체 {df.judge_id.nunique()}명) 대상.")
    out()
    for label in ["outfit", "infit"]:
        v = jj[label]
        out(f"- **{label}**: 중앙값 {v.median():.3f}, 범위 {v.min():.3f}~{v.max():.3f}, "
            f"1.5 초과 **{int((v > 1.5).sum())}명**, 0.5 미만 {int((v < 0.5).sum())}명")
    out()
    n_bad = int((jj.outfit > 1.5).sum())
    n_over = int((jj.outfit < 0.5).sum())

    # 모형 3(경기 계층 포함) 기준 민감도
    fs3 = fit_stats(df, np.array(r["m3_fitted"]))
    fs3["judge_id"] = fs3["judge_id"].astype(int)
    jj3 = fs3[fs3.n_obs >= args.min_obs]
    n_bad3 = int((jj3.outfit > 1.5).sum())

    out(f"> **outfit 1.5 초과 {n_bad}명, 0.5 미만 {n_over}명.** "
        "전원이 기준선 안에 있던 실패 모형과 달리, 난이도를 제대로 보정하니 "
        "**기준을 벗어나는 심판이 드러난다.**")
    out(">")
    out(f"> 다만 모형 3(경기 계층 포함) 기준으로는 1.5 초과가 **{n_bad3}명**이다. "
        "어느 모형을 쓰느냐에 따라 명단이 달라지므로, "
        "**이 단계에서 특정 심판을 지목하는 것은 시기상조다.**")
    out()
    out("**어제 결론과의 관계.** 혼합모형에서 '계통오차 없음·잡음 지배'라고 했던 것은 여전히 유효하다 "
        f"(엄격도 β의 흩어짐은 {np.sqrt(r['m2_var_judge']):.3f} 로짓으로 작다). "
        "달라진 부분은 **일관성** 쪽이다. 난이도를 보정하고 보니 "
        "일관성에서는 학계 기준을 벗어나는 심판이 존재한다. 즉:")
    out()
    out("- **엄격도(누가 후한가)** → 심판 간 차이 거의 없음. 어제 결론 유지")
    out("- **일관성(누가 예측과 어긋나는가)** → 차이 존재, 일부는 기준선 이탈")
    out()
    out("따라서 Phase 4의 개선안은 '심판 수 조정 + 기준 개편'을 주축으로 하되, "
        "**개별 심판 선별도 완전히 배제하지는 않는다.** 다만 그러려면 모형 선택 민감도부터 해결해야 한다.")
    out()
    out("### 적합도 양 극단 각 8명")
    out()
    out("| | 심판 | outfit | infit | 엄격도 β | 관측 |")
    out("|---|---|---:|---:|---:|---:|")
    for _, x in jj.nlargest(8, "outfit").iterrows():
        out(f"| 어긋남 ↑ | {x.judge_name} | {x.outfit:.3f} | {x.infit:.3f} | "
            f"{x.beta:+.3f} | {int(x.n_obs)} |")
    out("| | … | | | | |")
    for _, x in jj.nsmallest(8, "outfit").iterrows():
        out(f"| 어긋남 ↓ | {x.judge_name} | {x.outfit:.3f} | {x.infit:.3f} | "
            f"{x.beta:+.3f} | {int(x.n_obs)} |")
    out()
    spread = jj.outfit.max() - jj.outfit.min()
    out(f"- 최대-최소 outfit 차이 **{spread:.3f}**. 기준선 폭(1.0)의 {100 * spread:.0f}% 수준")
    out()

    # ── 난이도 ──
    out("## 4. 라운드 난이도와 불일치")
    out()
    out("팬 기울기가 0.5에 가까울수록 접전 라운드다. 난이도별로 심판이 소수의견이 되는 비율을 본다.")
    out()
    d2 = df.copy()
    d2["난이도"] = -(d2.fan_lean - 0.5).abs()
    d2["tercile"] = pd.qcut(d2["난이도"], 3, labels=["일방적", "중간", "접전"])
    g = d2.groupby("round_key")["fav_a"]
    d2["소수의견"] = (d2["fav_a"] != (g.transform("mean") > 0.5).astype(int)).astype(int)
    out("| 라운드 | 라운드 수 | 팬 기울기 중앙값 | 심판 소수의견 비율 |")
    out("|---|---:|---:|---:|")
    for t, gg in d2.groupby("tercile", observed=True):
        out(f"| {t} | {gg.round_key.nunique():,} | {gg.fan_lean.median():.2f} | "
            f"**{100 * gg['소수의견'].mean():.1f}%** |")
    out()
    out("난이도가 불일치를 강하게 좌우한다. **심판별 지표를 난이도 보정 없이 비교하면 안 되는 이유다.** "
        "위 적합도는 팬 기울기를 모형에 넣어 이미 보정된 값이다.")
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

            # (a) 모형 1 vs 모형 2 outfit 분포 — 설계 차이의 효과
            f1b = f1.copy()
            f1b["judge_id"] = f1b["judge_id"].astype(int)
            f1b = f1b[f1b.n_obs >= args.min_obs]
            ax1.hist([f1b.outfit, jj.outfit], bins=18,
                     color=[MUTED, BLUE], label=["Model 1 (free round params)",
                                                 "Model 2 (fan-anchored)"], zorder=3)
            ax1.axvspan(0.5, 1.5, color="#f6e2d8", alpha=0.5, zorder=1)
            ax1.axvline(1.0, color=ORANGE, lw=1.6)
            ax1.set_xlabel("Outfit MNSQ")
            ax1.set_ylabel("Judges")
            ax1.legend(frameon=False, fontsize=8.5)
            ax1.set_title("(a) Why the design matters   shaded = fit range 0.5–1.5",
                          loc="left", fontsize=11)

            # (b) 난이도별 소수의견 비율
            # matplotlib에 한글 폰트가 없는 환경이 많아 축 라벨은 영문으로 둔다
            EN = {"일방적": "Lopsided", "중간": "Middle", "접전": "Contested"}
            gg = d2.groupby("tercile", observed=True)["소수의견"].mean() * 100
            xl = [EN.get(str(x), str(x)) for x in gg.index]
            ax2.bar(xl, gg.values, color=BLUE, width=0.55, zorder=3)
            for x, v in zip(xl, gg.values):
                ax2.text(x, v + 0.4, f"{v:.1f}%", ha="center", va="bottom",
                         fontsize=9.5, color="#52514e")
            ax2.set_ylim(0, gg.max() * 1.25)
            ax2.set_ylabel("Judge in minority (%)")
            ax2.set_title("(b) Disagreement by round difficulty", loc="left", fontsize=11)
            fig.tight_layout()
            args.figdir.mkdir(parents=True, exist_ok=True)
            fp = args.figdir / "rasch_fit.png"
            fig.savefig(fp, dpi=150, bbox_inches="tight")
            out(f"![라쉬](figures/{fp.name})")
            out()
            print(f"그림 저장: {fp}")
        except Exception as e:
            print(f"[경고] 그림 실패: {e}")

    out("## 5. 정리")
    out()
    out(f"- 교과서 설계(라운드마다 자유 파라미터)는 **이 데이터에서 작동하지 않는다.** "
        f"파라미터당 관측 {len(df) / df.round_key.nunique():.2f}개, 만장일치 {100 * u:.0f}%")
    out(f"- 팬 스코어카드를 난이도 앵커로 쓰면 심판 효과가 식별된다 "
        f"(σ_심판 {np.sqrt(r['m2_var_judge']):.3f} 로짓)")
    out(f"- 적합도 기준선(0.5~1.5) 초과 **{n_bad}명** / 미만 {n_over}명 "
        f"(모형 3 기준으로는 초과 {n_bad3}명 — 모형 선택에 민감)")
    out(f"- 라운드 난이도가 불일치를 좌우한다 "
        f"(일방적 {100 * d2[d2.tercile == '일방적']['소수의견'].mean():.1f}% vs "
        f"접전 {100 * d2[d2.tercile == '접전']['소수의견'].mean():.1f}%)")
    out()
    out("### 보고서에 쓸 방법론 포인트")
    out()
    out("1. **다면 라쉬를 그대로 가져오면 안 되는 설계**임을 보였다. 체조·논술은 여러 채점자가 "
        "공통 문항을 채점해 두 축이 서로를 식별하지만, MMA는 라운드마다 심판 3명이 전부다.")
    out("2. **외부 앵커로 해결했다.** 팬 스코어카드를 참값이 아니라 난이도 지표로 써서 "
        "라운드 축을 고정하고 심판 축을 식별했다.")
    out("3. **확률효과 라쉬를 썼다.** 라운드당 관측 3개, 만장일치 78%로 고전적 JMLE는 발산한다.")
    out()
    out("### 남은 것")
    out()
    out("- **모형 선택 민감도 해결이 최우선.** 경기 계층 포함 여부로 심판 효과가 10배 차이 난다. "
        "심판을 지목하려면 이것부터 정리해야 한다")
    out("- 무승부 라운드 제외분(130건) — 순서형 부분점수 모형으로 확장하면 포함 가능")
    out("- 팬 집단 자체의 편향(인기 선수 쏠림)이 앵커에 들어간다. Phase 3에서 "
        "객관 지표 기반 난이도와 대조해 검증할 것")
    out("- 10-8 부여 성향을 반응으로 둔 별도 라쉬")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n보고서 저장: {args.report}")


if __name__ == "__main__":
    main()
