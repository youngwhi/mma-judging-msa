#!/usr/bin/env python3
"""
최종_그림.py — 최종보고서·발표용 그림 4장 (저장된 예측값과 생성 결과만 읽는다. 새 분석 없음)

    F1  위험점수 상위 비율별 갈림 포착률 — 교차검증 / 시기 분리 평가 (두 패널, 같은 축)
    F2  상위 20% 에서 단일 지표 대비 포착률 차이와 95% 구간 — 최종평가.py 와 같은 재표집
    F3  패널 재현 실패율 R₃ — 가정별 범위 (A1~A4 식별 범위, 대칭 베타 값, 공통 충격 ρ = 0.10, A3 자유 완화)
    F4  주 모형(로지스틱) 계수와 이벤트 군집 강건 95% 구간 (logit_coef.csv 가 있을 때)

    python 30_분석/최종_그림.py --out 40_산출물/최종/그림
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from 최종평가 import BASE, COMP, MAIN, SEED, SETS, TOP, capture, evaluate  # noqa: E402

for fam in ("Noto Sans CJK JP", "Noto Sans CJK KR", "Malgun Gothic", "AppleGothic", "NanumGothic"):
    if any(fam in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams.update({"axes.axisbelow": True, "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "figure.dpi": 150})
INK, INK2 = "#191919", "#666666"
COL = {BASE: "#666666", MAIN: "#257de0", COMP: "#f47230", "무작위": "#9c9c9c"}       # 참고 팔레트 1·2번 + 중립
NAME = {BASE: "단일 지표 (기준선)", MAIN: "로지스틱 (주 모형)", COMP: "부스팅 (비교 모형)"}


def f1(out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    grid = np.linspace(0.01, 1, 100)
    for ax, key in zip(axes, ("cv", "ho")):
        d = pd.read_csv(HERE / "출력" / SETS[key][1], index_col=0, encoding="utf-8-sig")
        y = d.y_split.values.astype(int)
        ax.plot(grid, grid, ls=(0, (4, 3)), color=COL["무작위"], lw=1.5, label="무작위")
        at = {}
        for c in (BASE, MAIN, COMP):
            cu = [capture(y, d[c].values.astype(float), g) for g in grid]
            ax.plot(grid, cu, color=COL[c], lw=2, label=NAME[c])
            at[c] = capture(y, d[c].values.astype(float), TOP)
        # 상위 20% 값: 겹치지 않게 아래쪽 빈 곳에 세로로 쌓는다 (값 큰 순)
        for i, c in enumerate(sorted(at, key=at.get, reverse=True)):
            ax.plot(TOP, at[c], "o", color=COL[c], ms=6, mec="white", mew=1.5, zorder=5)
            ax.text(TOP + 0.03, 0.17 - 0.06 * i, f"상위 20%: {100*at[c]:.1f}%", color=INK, fontsize=8.5, va="center")
            ax.plot([TOP + 0.012, TOP + 0.025], [0.17 - 0.06 * i] * 2, color=COL[c], lw=3, solid_capstyle="round")
        ax.axvline(TOP, color=INK2, lw=0.8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel("위험점수 상위 비율")
        ax.set_title(("교차검증 2014~2023" if key == "cv" else "시기 분리 평가 2024-01~2026-09") + f"  (n = {len(d):,}, 갈림 {100*y.mean():.1f}%)", fontsize=10, color=INK, loc="left")
    axes[0].set_ylabel("갈린 라운드 포착률")
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.tight_layout(); fig.savefig(out / "F1_상위포착_곡선.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def f2(out):
    res = {k: evaluate(pd.read_csv(HERE / "출력" / v[1], index_col=0, encoding="utf-8-sig"), np.random.default_rng(SEED)) for k, v in SETS.items()}
    rows = []
    for c in (MAIN, COMP):
        for key, lab in (("cv", "교차검증"), ("ho", "시기 분리")):
            r = res[key]; d = r["pt"][c][TOP] - r["pt"][BASE][TOP]
            lo, hi = np.percentile(r["bc"][c][TOP] - r["bc"][BASE][TOP], [2.5, 97.5])
            rows.append((f"{NAME[c].split(' (')[0]} · {lab}", d, lo, hi, COL[c]))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, (lab, d, lo, hi, col) in enumerate(rows[::-1]):
        ax.plot([100 * lo, 100 * hi], [i, i], color=col, lw=2)
        ax.plot(100 * d, i, "o", color=col, ms=8, mec="white", mew=2)
        ax.annotate(f"{100*d:+.1f}%p  ({100*lo:+.1f} ~ {100*hi:+.1f})", (100 * hi, i), xytext=(8, -3), textcoords="offset points", fontsize=8.5, color=INK)
    ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=9.5)
    ax.set_xlabel("상위 20% 포착률 — 단일 지표 대비 차이 (%p, 이벤트 재표집 95% 구간)")
    ax.grid(axis="y", visible=False)
    lo_all = min(r[2] for r in rows); hi_all = max(r[3] for r in rows)
    ax.set_xlim(100 * lo_all - 2, 100 * hi_all + 9)
    fig.tight_layout(); fig.savefig(out / "F2_단일지표대비_차이.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def f3(out):
    from 부분식별_보완 import beta_value, bounds_closed
    from 패널_부분식별 import lp_bound
    from 패널_의존시나리오 import targets as targets_rho
    lab = pd.read_csv(ROOT / "40_산출물" / "검토용_2026-10" / "labels_L3_rounds.csv")
    S = float(lab.y_split.mean())
    lo, hi, _ = bounds_closed(S); _, rb = beta_value(S)
    grid = np.linspace(0, 1, 201); rho = 0.10
    fr = targets_rho(grid, rho)["R_3"]; gS = (1 - rho) * 3 * grid * (1 - grid)
    rlo, _ = lp_bound(grid, fr, gS, S, "min"); rhi, _ = lp_bound(grid, fr, gS, S, "max")
    rows = [("A1~A4 (패널 내 독립)\n식별 범위", lo, hi, rb, "#257de0"),
            (f"공통 충격 의존 ρ = {rho:.2f}\n(한 가지 모양)", rlo, rhi, None, "#6a4ce2"),
            ("패널 내 의존을 자유롭게\n(A3 를 버림)", 0.0, 0.5, None, "#9c9c9c")]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for i, (lab_, a, b, pt, col) in enumerate(rows[::-1]):
        ax.barh(i, 100 * (b - a), left=100 * a, height=0.42, color=col, alpha=0.85)
        ax.annotate(f"{100*a:.1f} ~ {100*b:.1f}%", (100 * b, i), xytext=(6, -3), textcoords="offset points", fontsize=9, color=INK)
        if pt is not None:
            ax.plot(100 * pt, i, "D", color="white", mec=INK, ms=7)
            ax.annotate(f"대칭 베타 {100*pt:.1f}%", (100 * pt, i), xytext=(0, 17), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=9)
    ax.set_xlim(0, 62); ax.set_xlabel(f"$R_3$ = 두 독립 3인 패널의 다수결 승자가 다를 확률 (%) — 갈림 비율 S = {100*S:.2f}% 는 모든 줄에서 같다")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(out / "F3_재현실패율_가정별범위.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def f4(out):
    p = HERE / "출력" / "logit_coef.csv"
    if not p.exists():
        print("logit_coef.csv 없음 — F4 생략"); return
    cf = pd.read_csv(p, encoding="utf-8-sig")
    name = {"sig_close": "유효타 격차 비율 (클수록 일방적)", "sig_tot": "활동량 (유효타 합)", "ctrl_absd": "컨트롤 시간 격차", "round_no": "라운드 번호", "kd_any": "넉다운 발생"}
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for i, r in enumerate(cf.iloc[::-1].itertuples()):
        ax.plot([r.하한, r.상한], [i, i], color="#257de0", lw=2)
        ax.plot(r.계수, i, "o", color="#257de0", ms=8, mec="white", mew=2)
        ax.annotate(f"{(r.계수 if abs(r.계수) >= 0.005 else 0.0):+.2f}  (승산비 {np.exp(r.계수):.2f})", (r.상한, i), xytext=(8, -3), textcoords="offset points", fontsize=8.5, color=INK)
    ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_yticks(range(len(cf))); ax.set_yticklabels([name.get(v, v) for v in cf.변수[::-1]], fontsize=9.5)
    ax.set_xlabel("표준화 계수 (로짓, 1 SD 당) · 95% 구간 = 이벤트 군집 강건 · 2014~2023")
    ax.grid(axis="y", visible=False)
    x0, x1 = cf.하한.min(), cf.상한.max(); ax.set_xlim(min(x0, 0) - 0.05, max(x1, 0) + 0.45)
    fig.tight_layout(); fig.savefig(out / "F4_로지스틱_계수.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "40_산출물" / "최종" / "그림")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for f in (f1, f2, f3, f4):
        f(a.out); print("완료", f.__name__)


if __name__ == "__main__":
    main()
