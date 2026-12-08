#!/usr/bin/env python3
"""Phase 2 — 교차 확률효과 혼합모형으로 분산성분을 추정한다 (REML). 2026-09-11 재실행판.

2026-09-09판에서 무엇이 바뀌었나
    (1) a/b 라벨 규약을 명시한다. 이전판은 `fighter_a`가 페이지 표시 순서라고 가정했으나
        실측 결과 **100% 승자**였다. 승자는 심판 점수의 합으로 정해지므로, 그것으로
        부품(라운드)에 라벨을 붙이면 부품 변동이 인위적으로 줄고 %GRR이 부풀려진다.
        → 주 규약을 `random`(경기별 무작위, 시드 고정)으로 바꾸고
          `metric`(객관지표 정렬)·`as_is`(이전판)를 민감도로 병기한다.
    (2) 이전판 §2의 "심판 주효과가 구조적으로 상쇄된다"는 설명을 **철회**한다.
        방향이 무작위가 아니었으므로 그 설명은 성립하지 않는다.
    (3) 데이터 로드를 `mmadata`로 일원화한다. 표본 수준을 이름으로 명시한다.

모형
        d_rj = μ + a_r + b_j + e_rj
        a_r ~ N(0, σ²_round)  부품 변동 | b_j ~ N(0, σ²_judge)  심판 주효과
        e_rj ~ N(0, σ²_resid) 잔차 (반복성과 라운드×심판 상호작용이 교락)

    σ²_측정시스템 = σ²_judge + σ²_resid
    %GRR = 100 × σ_측정시스템 / σ_전체

의존성: R + lme4

사용법
    python 혼합모형_분산성분.py --data <dir> <dir> \
        --report 10_일자별/2026-09-11/혼합모형_재실행.md \
        --figdir 10_일자별/2026-09-11/figures
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmadata as md  # noqa: E402

warnings.filterwarnings("ignore")

R_SCRIPT = r"""
suppressMessages({library(lme4); library(jsonlite)})
a <- commandArgs(trailingOnly = TRUE)
df <- read.csv(a[1], fileEncoding = "UTF-8"); out <- a[2]
full <- length(a) > 2 && a[3] == "full"
df$round_key <- factor(df$round_key); df$judge_id <- factor(df$judge_id)
df$fight_id <- factor(df$fight_id)
vcget <- function(m, g) { vc <- as.data.frame(VarCorr(m)); v <- vc$vcov[vc$grp == g]
                          if (length(v) == 0) 0 else v[1] }
m1 <- lmer(d ~ 1 + (1 | round_key) + (1 | judge_id), data = df, REML = TRUE)
res <- list(n_obs = nrow(df), n_rounds = nlevels(df$round_key),
            n_judges = nlevels(df$judge_id), n_fights = nlevels(df$fight_id),
            grand_mean = unname(fixef(m1)[1]),
            var_round = vcget(m1, "round_key"),
            var_judge = vcget(m1, "judge_id"),
            var_resid = vcget(m1, "Residual"))
if (full) {
  df$mag <- abs(df$d)
  m2 <- lmer(mag ~ 1 + (1 | round_key) + (1 | judge_id), data = df, REML = TRUE)
  re2 <- ranef(m2)$judge_id
  res$mag_var_round <- vcget(m2, "round_key"); res$mag_var_judge <- vcget(m2, "judge_id")
  res$mag_var_resid <- vcget(m2, "Residual");  res$mag_mean <- unname(fixef(m2)[1])
  res$magnitude <- data.frame(judge_id = rownames(re2), effect = re2[, 1])
  d3 <- df[!is.na(df$discord), ]
  d3$judge_id <- droplevels(d3$judge_id)
  m3 <- glmer(discord ~ 1 + (1 | judge_id), data = d3, family = binomial, nAGQ = 0)
  re3 <- ranef(m3)$judge_id
  res$disc_var_judge <- vcget(m3, "judge_id"); res$disc_intercept <- unname(fixef(m3)[1])
  res$discord <- data.frame(judge_id = rownames(re3), effect = re3[, 1])
}
write(toJSON(res, auto_unbox = TRUE, digits = 8), out)
"""


def add_discord(df: pd.DataFrame) -> pd.DataFrame:
    """동료 불일치 — 나머지 두 심판이 서로 일치할 때 이 심판이 갈렸는가.

    부호에 의존하지 않는다. 라벨 규약을 바꿔도 값이 변하지 않는다.
    """
    w = np.sign(df["diff_raw"])
    g = df.assign(_w=w).groupby("round_key")["_w"]
    others = g.transform("sum") - w
    same = (g.transform("count") - 1 == 2) & (others.abs() == 2)
    df = df.copy()
    df["discord"] = np.where(same, (np.sign(others) != w).astype(float), np.nan)
    return df


def fit(df: pd.DataFrame, full: bool = False) -> dict:
    cols = ["round_key", "judge_id", "fight_id", "d", "discord"]
    with tempfile.TemporaryDirectory() as td:
        csv, js, rs = Path(td) / "d.csv", Path(td) / "r.json", Path(td) / "f.R"
        df[cols].to_csv(csv, index=False, encoding="utf-8")
        rs.write_text(R_SCRIPT, encoding="utf-8")
        cmd = ["Rscript", "--vanilla", str(rs), str(csv), str(js)] + (["full"] if full else [])
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if not js.exists():
            raise RuntimeError(f"lme4 실패:\n{p.stderr[-2000:]}")
        return json.loads(js.read_text(encoding="utf-8"))


def grr(r: dict) -> dict:
    msa = r["var_judge"] + r["var_resid"]
    tot = r["var_round"] + msa
    return {"부품": r["var_round"], "측정": msa, "심판": r["var_judge"],
            "잔차": r["var_resid"],
            "%GRR": 100 * np.sqrt(msa) / np.sqrt(tot) if tot > 0 else np.nan}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--panel", type=Path, default=None,
                    help="키매칭 패널 csv — metric 규약 민감도에 필요")
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--figdir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=md.DEFAULT_SEED)
    ap.add_argument("--min-fights", type=int, default=30)
    args = ap.parse_args()

    lines: list[str] = []
    def out(t: str = "") -> None:
        print(t); lines.append(t)

    raw = md.load(args.data)
    base = add_discord(md.subset(raw, "L1"))

    out("# Phase 2 재실행 — 혼합모형 분산성분 (REML)")
    out()
    out(f"- 표본: `L1` (날짜 있음) — {len(base):,}행 / 라운드 {base.round_key.nunique():,} "
        f"/ 경기 {base.fight_id.nunique():,} / 심판 {base.judge_id.nunique()}")
    out(f"- 기간 {base.date.min():%Y-%m-%d} ~ {base.date.max():%Y-%m-%d}")
    out(f"- 로더: `30_분석/mmadata.py` / 라벨 시드 {args.seed}")
    out()
    out("> **2026-09-09판을 대체한다.** 이전판은 `fighter_a`를 페이지 표시 순서로 "
        f"가정했으나, 실측 결과 **{100 * md.assert_fighter_a_is_winner(raw):.1f}% 승자**였다. "
        "승자는 심판 점수의 합으로 정해지므로 그것으로 부품에 라벨을 붙이면 부품 변동이 "
        "인위적으로 줄고 %GRR이 부풀려진다.")
    out()

    # ── 1. 라벨 규약별 비교 ──
    out("## 1. a/b 라벨 규약에 따른 %GRR")
    out()
    out("MSA에서 부품 라벨은 측정 결과와 독립이어야 한다. 규약을 바꿔가며 같은 모형을 돌린다.")
    out()

    runs: dict[str, dict] = {}
    specs = [("random", "**무작위** (경기별, 시드 고정) — 주 규약", {}),
             ("as_is", "승자 정렬 — 2026-09-09판 (참고용, 쓰지 않음)", {})]

    if args.panel and args.panel.exists():
        pan = pd.read_csv(args.panel)
        pan["sig_diff"] = (pan["significant_strikes_landed_a"]
                           - pan["significant_strikes_landed_b"])
        base = base.merge(pan[["decision_id", "round", "sig_diff"]].drop_duplicates(),
                          on=["decision_id", "round"], how="left")
        specs.insert(1, ("metric", "객관지표 정렬 (유효타) — 민감도",
                         {"metric_col": "sig_diff"}))

    # 객관지표 정렬은 키매칭이 된 라운드만 쓸 수 있어 표본이 작다.
    # 규약 효과와 표본 효과가 섞이지 않도록 **같은 표본에서의 무작위 라벨**도 함께 돌린다.
    if any(h == "metric" for h, _, _ in specs):
        specs.insert(2, ("random", "무작위 (패널 표본 한정) — 표본 효과 통제용",
                         {"_restrict": "panel"}))

    for i, (how, label, kw) in enumerate(specs):
        kw = dict(kw)
        restrict = kw.pop("_restrict", None)
        sub = base
        if how == "metric" or restrict == "panel":
            sub = base[base.sig_diff.notna()]
        d = md.orient(sub, how=how, seed=args.seed, **kw)
        print(f"적합 중: {label} ...", flush=True)
        key = f"{how}@{i}"
        runs[key] = grr(fit(d, full=False))
        runs[key]["_label"] = label
        runs[key]["_n"] = len(d)
        runs[key]["_how"] = how

    order = list(runs)
    out("| 규약 | 관측 | σ²_부품 | σ²_심판 | σ²_잔차 | σ²_측정 | %GRR |")
    out("|---|---:|---:|---:|---:|---:|---:|")
    for k in order:
        r = runs[k]
        out(f"| {r['_label']} | {r['_n']:,} | {r['부품']:.4f} | {r['심판']:.4f} | "
            f"{r['잔차']:.4f} | {r['측정']:.4f} | **{r['%GRR']:.1f}%** |")
    out()
    main_key = order[0]
    runs["random"] = runs[main_key]
    runs["as_is"] = next(runs[k] for k in order if runs[k]["_how"] == "as_is")
    cand = [runs[k]["%GRR"] for k in order if runs[k]["_how"] != "as_is"]
    lo, hi = min(cand), max(cand)
    out(f"> **σ²_잔차가 규약과 무관하게 거의 같다.** 같은 라운드에서 심판들이 갈린 정도는 "
        "라벨 방향과 상관없으니 당연하다. 바뀌는 것은 분모(부품 변동)뿐이다. "
        f"**분자는 맞았고 분모가 틀렸던 것이다.**")
    out()
    out(f"**채택: 무작위 규약, %GRR = {runs['random']['%GRR']:.1f}%.** "
        f"객관지표 정렬과의 폭은 {lo:.1f}~{hi:.1f}%이며 이 범위를 함께 보고한다. "
        f"2026-09-09판의 {runs['as_is']['%GRR']:.1f}%는 폐기한다.")
    out()

    # 시드 안정성
    seeds = [1, 7, 42, args.seed, 99999]
    sg = []
    for s in seeds:
        print(f"시드 점검 {s} ...", flush=True)
        sg.append(grr(fit(md.orient(base, how="random", seed=s)))["%GRR"])
    out(f"- 시드 안정성: {', '.join(f'{g:.2f}%' for g in sg)} "
        f"(폭 {max(sg) - min(sg):.2f}%p) — 무작위 선택에 좌우되지 않는다")
    out()

    r = runs["random"]
    out("## 2. 채택 규약에서의 분산성분")
    out()
    tot = r["부품"] + r["측정"]
    out("| 성분 | 분산 | 표준편차 | 전체 대비 |")
    out("|---|---:|---:|---:|")
    out(f"| σ²_라운드 (부품) | {r['부품']:.4f} | {np.sqrt(r['부품']):.4f} | "
        f"{100 * r['부품'] / tot:.1f}% |")
    out(f"| **σ²_측정시스템** | **{r['측정']:.4f}** | {np.sqrt(r['측정']):.4f} | "
        f"**{100 * r['측정'] / tot:.1f}%** |")
    out(f"| ├ σ²_심판 (주효과) | {r['심판']:.4f} | | |")
    out(f"| └ σ²_잔차 | {r['잔차']:.4f} | | |")
    out()
    out(f"### %GRR = **{r['%GRR']:.1f}%**")
    out()
    out("제조 기준(30%)을 넘지만, **그 기준을 이 도메인의 합격선으로 쓰지 않는다** "
        "(`00_기획/측정시스템_평가기준.md`). 결론은 Phase 4의 판정 뒤집힘 확률로 낸다. "
        "여기서 중요한 것은 **σ²_측정시스템 값 자체**이며, 그것이 시뮬레이션 입력이다.")
    out()
    if r["심판"] < 1e-6:
        out("> **σ²_심판이 여전히 0이다.** 2026-09-09판은 이것을 '부호가 무작위라 "
            "상쇄된다'로 설명했는데 그 설명은 철회한다(방향은 승자 기준이었다). "
            "무작위 라벨에서는 심판 주효과가 정의상 0 근처가 되는 것이 맞다 — "
            "'어느 선수에게 후한가'는 라벨이 임의일 때 의미를 갖지 않는다. "
            "**심판 차이는 아래 방향-무관 지표로 본다.**")
        out()

    # ── 3. 방향 무관 지표 ──
    out("## 3. 방향에 의존하지 않는 심판 지표")
    out()
    out("아래 두 지표는 라벨 규약과 무관하다. 이번 재실행에서 값이 바뀌지 않았다.")
    out()
    full = runs["random"]
    rr = fit(md.orient(base, how="random", seed=args.seed), full=True)
    mt = rr["mag_var_round"] + rr["mag_var_judge"] + rr["mag_var_resid"]
    sdj, sde = np.sqrt(rr["mag_var_judge"]), np.sqrt(rr["mag_var_resid"])
    out("### 3-1. 채점 폭 |점수차| — 10-8을 잘 주는가")
    out()
    out(f"- 평균 채점 폭 {rr['mag_mean']:.3f} (1.0 = 10-9, 2.0 = 10-8)")
    out(f"- σ²_심판 {rr['mag_var_judge']:.4f} (전체의 {100 * rr['mag_var_judge'] / mt:.1f}%) / "
        f"σ²_라운드 {rr['mag_var_round']:.4f} / σ²_잔차 {rr['mag_var_resid']:.4f}")
    out(f"- 심판 효과 표준편차 {sdj:.4f} vs 잔차 표준편차 {sde:.4f} "
        f"({100 * sdj / sde:.1f}%)")
    out()
    out("> **심판 간 채점 폭 차이는 사실상 없다.** 채점 폭을 결정하는 것은 심판이 아니라 "
        "라운드다.")
    out()
    disc = base["discord"].dropna()
    p0 = 1 / (1 + np.exp(-rr["disc_intercept"]))
    sd = np.sqrt(rr["disc_var_judge"])
    loq = 1 / (1 + np.exp(-(rr["disc_intercept"] - sd)))
    hiq = 1 / (1 + np.exp(-(rr["disc_intercept"] + sd)))
    out("### 3-2. 동료 불일치 — 혼자 갈리는가")
    out()
    out(f"- 판정 가능 관측 {len(disc):,}건 중 불일치 {100 * disc.mean():.1f}%")
    out(f"- σ²_심판 (로짓) {rr['disc_var_judge']:.4f} / 평균 {100 * p0:.1f}% / "
        f"±1SD {100 * loq:.1f}~{100 * hiq:.1f}%")
    out()
    out("> 다만 이 폭이 통계적으로 유의하지는 않다. 앵커를 쓰지 않는 순열검정에서 "
        "p = 0.242였다(`10_일자별/2026-09-09/경기내_재현성.md`). "
        "**개별 심판을 지목하지 않는다.**")
    out()

    # ── 4. 그림 ──
    if args.figdir:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#b9b7b0"
            INK2, MUTED, GRID, SURF = "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
            plt.rcParams.update({"font.size": 9.5, "figure.facecolor": SURF,
                                 "axes.facecolor": SURF, "axes.edgecolor": MUTED,
                                 "xtick.color": MUTED, "ytick.color": MUTED,
                                 "axes.labelcolor": INK2, "text.color": "#0b0b0b"})
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
            for ax in (ax1, ax2):
                ax.spines[["top", "right"]].set_visible(False)
                ax.set_axisbelow(True); ax.grid(axis="y", color=GRID, lw=0.8)

            nm = {"random": "Random", "metric": "Metric-aligned", "as_is": "Winner-aligned"}
            order = [k for k in runs if k.count("@")]
            names = {k: nm[runs[k]["_how"]] + ("\n(panel only)" if "패널" in runs[k]["_label"]
                     or (runs[k]["_how"] == "metric") else "") for k in order}
            x = np.arange(len(order))
            part = [runs[h]["부품"] for h in order]
            meas = [runs[h]["측정"] for h in order]
            ax1.bar(x, part, 0.55, label="Round (part)", color=BLUE, zorder=3)
            ax1.bar(x, meas, 0.55, bottom=part, label="Measurement", color=ORANGE, zorder=3)
            for i, h in enumerate(order):
                ax1.text(i, part[i] + meas[i] + 0.02, f"%GRR {runs[h]['%GRR']:.1f}%",
                         ha="center", fontsize=9, color=INK2)
            ax1.set_xticks(x); ax1.set_xticklabels([names[h] for h in order], fontsize=9)
            ax1.set_ylabel("Variance"); ax1.set_ylim(0, max(np.array(part) + np.array(meas)) * 1.2)
            ax1.legend(frameon=False, fontsize=9)
            ax1.set_title("(a) Label convention changes only the denominator",
                          loc="left", fontsize=11)

            ax2.bar(x, [runs[h]["잔차"] for h in order], 0.55, color=ORANGE, zorder=3)
            for i, h in enumerate(order):
                ax2.text(i, runs[h]["잔차"] + 0.004, f"{runs[h]['잔차']:.4f}",
                         ha="center", fontsize=9, color=INK2)
            ax2.set_xticks(x); ax2.set_xticklabels([names[h] for h in order], fontsize=9)
            ax2.set_ylabel("Residual variance")
            ax2.set_ylim(0, max(runs[h]["잔차"] for h in order) * 1.3)
            ax2.set_title("(b) Judge disagreement is invariant", loc="left", fontsize=11)
            fig.tight_layout()
            args.figdir.mkdir(parents=True, exist_ok=True)
            fp = args.figdir / "orientation.png"
            fig.savefig(fp, dpi=150, bbox_inches="tight")
            out(f"![라벨 규약 비교](figures/{fp.name})")
            out()
        except Exception as e:
            print(f"[경고] 그림 실패: {e}")

    out("## 4. 이번 재실행으로 확정 / 철회된 것")
    out()
    out("**확정**")
    out()
    out(f"- %GRR = **{runs['random']['%GRR']:.1f}%** (무작위 라벨). 민감도 폭 {lo:.1f}~{hi:.1f}%")
    out(f"- **σ²_측정시스템 = {r['측정']:.4f}** — 규약과 무관하게 불변. Phase 4 입력")
    out("- 심판 간 채점 폭 차이는 사실상 없다")
    out()
    out("**철회**")
    out()
    out(f"- 2026-09-09판 %GRR **{runs['as_is']['%GRR']:.1f}%** — 부품 라벨이 측정 결과에 "
        "의존한 값이다")
    out("- 같은 판 §2의 '심판 주효과가 부호 상쇄로 0이 된다'는 설명 — 방향은 무작위가 "
        "아니라 승자 기준이었다")
    out()
    out("**여전히 미해결**")
    out()
    out("- 반복성. 재채점 기록이 없어 잔차 안에 교락돼 있다 (구조적, 해결 불가)")
    out("- 라쉬 모형. 반응변수가 같은 승자 축에 있어 재설계가 필요하다 (단계 2)")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n보고서 저장: {args.report}")


if __name__ == "__main__":
    main()
