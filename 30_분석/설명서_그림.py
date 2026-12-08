#!/usr/bin/env python3
"""50_설명서 그림 생성기.

설명서에 들어가는 그림은 전부 이 스크립트가 만든다. 손으로 그린 그림, 옮겨 적은 수치가 없게 하려는 것이다.
- 개념도: 원리 설명용. 수치가 들어가면 그림 안에 '예시'라고 적는다
- 실제 데이터 그림: 원본(20_원본보관)을 읽기만 하고, 그림에 찍힌 값을
  `50_설명서/그림/_그림수치.md`에 자동으로 기록한다

사용법 (프로젝트 루트에서)
    python 30_분석/설명서_그림.py              # 전체
    python 30_분석/설명서_그림.py --part 00 01  # 일부 편만
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("MMA_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT / "50_설명서" / "그림"
DATA = [ROOT / "20_원본보관/데이터원본/mmadecisions_2014-2024",
        ROOT / "20_원본보관/데이터원본/mmadecisions_2025-2026"]
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ── 글꼴 (윈도우: 맑은 고딕 / 리눅스: Noto CJK) ──────────────────────────────
for _f in font_manager.findSystemFonts():
    if any(k in _f for k in ("NotoSansCJK-Regular", "NotoSansCJK-Bold", "malgun", "Malgun", "NanumGothic")):
        try:
            font_manager.fontManager.addfont(_f)
        except Exception:
            pass
_names = {f.name for f in font_manager.fontManager.ttflist}
for cand in ["Malgun Gothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic", "AppleGothic"]:
    if cand in _names:
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

# ── 색 (모든 편에서 같은 뜻으로 쓴다) ────────────────────────────────────────
INK, MUTED, LINE, BG = "#222831", "#6b7280", "#c9ced6", "#f3f4f6"
BLUE = "#2f6db5"      # 공장/제조 쪽, 일치
ORANGE = "#d9822b"    # MMA 쪽, 갈림
GREEN = "#3a8f5c"     # 가능/채택
RED = "#c0392b"       # 불가/철회
PURPLE = "#7b5ea7"    # 현재 위치
T_BLUE, T_ORANGE, T_GREEN, T_RED, T_PURPLE = "#e6eef8", "#fbeee0", "#e5f2ea", "#f8e3e1", "#efe9f6"

LOG: dict[str, str] = {}


def note(fig_name: str, text: str) -> None:
    LOG[fig_name] = text


def box(ax, x, y, w, h, text, fc=BG, ec=LINE, color=INK, size=10, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.015",
                                fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=color, weight=weight, linespacing=1.45)


def arrow(ax, x1, y1, x2, y2, color=MUTED, lw=1.4, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                                 color=color, lw=lw, shrinkA=0, shrinkB=0))


def blank(w=10, h=5):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white", pad_inches=0.15)
    plt.close(fig)
    print("저장:", name)


# ══════════════════════════════════════════════════════════════════════════
# 00편 — 전체 지도
# ══════════════════════════════════════════════════════════════════════════

def fig00_timeline():
    """날짜는 00_기획/의사결정_기록.md 갱신 이력에서 가져왔다. Phase 경계는 대략이다."""
    ev = [  # (날짜, 설명, 다루는 편, 종류)  n=진행, x=되돌림·철회, f=외부 피드백
        ("2026-09-02", "주제 확정\n판정 = 측정", "01", "n"),
        ("2026-09-03", "데이터 실물 확인 (9/3~4)\n경기 합산뿐·재수집 불가", "02", "x"),
        ("2026-09-08", "라운드 점수\n수집 (~9/9)", "02", "n"),
        ("2026-09-09", "진단 5종 실행\n2017 검정 실패", "03~05", "x"),
        ("2026-09-11", "라벨 사고 발견\n%GRR 수정", "04", "x"),
        ("2026-09-16", "1차 재검토\n%GRR·28배 철회", "06", "x"),
        ("2026-09-18", "데이터 확장\n검토 반영", "07", "n"),
        ("2026-09-28", "교수님\n1차 피드백", "06", "f"),
        ("2026-09-30", "2차 재검토\n통과 기준 재설계", "07·08", "x"),
        ("2026-10-02", "데이터 전환\nPhase 2 종결", "07", "n"),
        ("2026-10-06", "Phase 3\n교차검증 결과", "08", "n"),
    ]
    phases = [("Phase 0  주제·문제 정의", "2026-09-01", "2026-09-06", T_BLUE),
              ("Phase 1  데이터", "2026-09-06", "2026-09-09", T_GREEN),
              ("Phase 2  불안정성 진단", "2026-09-09", "2026-10-02", T_ORANGE),
              ("Phase 3  위험 예측", "2026-10-02", "2026-10-10", T_PURPLE)]
    t0 = pd.Timestamp("2026-09-01")
    span = (pd.Timestamp("2026-10-10") - t0).days

    def xx(d):
        return (pd.Timestamp(d) - t0).days / span

    fig, ax = blank(15, 6.4)
    for name, a, b, c in phases:
        ax.add_patch(FancyBboxPatch((xx(a), 0.83), xx(b) - xx(a) - 0.003, 0.09,
                                    boxstyle="round,pad=0,rounding_size=0.008", fc=c, ec="none"))
        ax.text((xx(a) + xx(b)) / 2, 0.875, name, ha="center", va="center", fontsize=9.5, color=INK)
    ax.plot([0, 1], [0.5, 0.5], color=LINE, lw=2, zorder=0)
    colors = {"n": BLUE, "x": RED, "f": GREEN}
    for i, (d, txt, part, kind) in enumerate(ev):
        x = xx(d)
        up = i % 2 == 0
        yt = 0.68 if up else 0.27
        ax.plot([x, x], [0.5, yt - 0.06 if up else yt + 0.06], color=LINE, lw=1, zorder=0)
        ax.scatter([x], [0.5], s=75, color=colors[kind], zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(x, yt, txt, ha="center", va="center", fontsize=8.8, color=INK, linespacing=1.35)
        ax.text(x, yt + (0.085 if up else -0.085), f"{pd.Timestamp(d):%m/%d} · {part}편",
                ha="center", va="center", fontsize=7.8, color=MUTED)
    xn = xx("2026-10-08")
    ax.annotate("지금\n(10/8)", xy=(xn, 0.5), xytext=(xn, 0.10), ha="center", fontsize=9.5,
                color=PURPLE, weight="bold", arrowprops=dict(arrowstyle="-|>", color=PURPLE))
    for k, lab, x0 in [("n", "진행", 0.0), ("x", "되돌림·철회", 0.06), ("f", "외부 피드백", 0.15)]:
        ax.scatter([x0 + 0.005], [0.02], s=50, color=colors[k])
        ax.text(x0 + 0.015, 0.02, lab, va="center", fontsize=8.5, color=MUTED)
    ax.text(0, 1.0, "프로젝트 진행 지도 (2026-09-02 ~ 10-08)", fontsize=13, weight="bold", color=INK, va="top")
    ax.text(1, 1.0, "날짜 출처: 의사결정_기록 갱신 이력 · Phase 경계는 대략", fontsize=8, color=MUTED,
            va="top", ha="right")
    save(fig, "00_진행지도.png")
    n_x = sum(1 for e in ev if e[3] == "x")
    note("00_진행지도", f"표시한 사건 {len(ev)}개 중 되돌림·철회가 들어간 사건 {n_x}개 (문서 정리, 데이터 계산 아님)")


def fig00_story():
    fig, ax = blank(15, 3.3)
    steps = [("출발", "판정이 이상할 때가\n있다", BG),
             ("재정의 · 01편", "심판 = 측정기\n판정 = 측정값", T_BLUE),
             ("진단 · 04~07편", "판정은 얼마나\n흔들리나?", T_ORANGE),
             ("발견 · 05편", "흔들림은 심판보다\n라운드에 몰려 있다", T_ORANGE),
             ("예측 · 08편", "흔들릴 라운드를\n골라낼 수 있나?", T_PURPLE),
             ("설계 · 다음 단계", "제한된 재검토 예산을\n어디에 쓸까?", T_GREEN)]
    w = 0.142
    gap = (1 - w * len(steps)) / (len(steps) - 1)
    for i, (h, t, c) in enumerate(steps):
        x = i * (w + gap)
        ax.text(x + w / 2, 0.88, h, ha="center", fontsize=9.5, color=MUTED)
        box(ax, x, 0.28, w, 0.48, t, fc=c, size=10.5)
        if i < len(steps) - 1:
            arrow(ax, x + w + 0.006, 0.52, x + w + gap - 0.006, 0.52)
    ax.text(0, 0.06, "\"정답(참값)\"이 한 번도 등장하지 않는 구조 — 이 프로젝트가 여러 번 고친 끝에 도착한 모양",
            fontsize=10, color=INK)
    save(fig, "00_한줄서사.png")


# ══════════════════════════════════════════════════════════════════════════
# 01편 — 문제를 품질 문제로 바꾸기
# ══════════════════════════════════════════════════════════════════════════

def fig01_mapping():
    fig, ax = blank(12, 5.6)
    ax.text(0.25, 0.97, "공장의 측정시스템", ha="center", fontsize=12.5, weight="bold", color=BLUE)
    ax.text(0.75, 0.97, "MMA 판정 시스템", ha="center", fontsize=12.5, weight="bold", color=ORANGE)
    rows = [("부품\n재는 대상", "라운드\n5분짜리 한 판"),
            ("측정자 3명\n같은 부품을 각자 잰다", "심판 3명\n같은 라운드를 각자 채점한다"),
            ("측정값\n예: 10.02mm", "점수\n예: 10-9"),
            ("측정기를 믿어도 되나?\n→ MSA로 확인", "판정을 믿어도 되나?\n→ 같은 방법으로 확인")]
    ys = [0.72, 0.51, 0.30, 0.06]
    for (l, r), y in zip(rows, ys):
        box(ax, 0.05, y, 0.40, 0.15, l, fc=T_BLUE, size=10)
        box(ax, 0.55, y, 0.40, 0.15, r, fc=T_ORANGE, size=10)
        arrow(ax, 0.46, y + 0.075, 0.54, y + 0.075, style="<|-|>")
    for y1, y2 in zip(ys[:-1], ys[1:]):
        for x in (0.25, 0.75):
            arrow(ax, x, y1 - 0.004, x, y2 + 0.154, color=LINE, lw=1.2)
    save(fig, "01_대응관계.png")


def fig01_split_real():
    import mmadata as md
    raw = md.load(DATA)
    L3 = md.subset(raw, "L1", "L2", "L3")
    # 원본은 fighter_a = 경기 승자. 라운드마다 '승자 쪽'을 준 심판 수를 센다 (방향 무관 집계라 라벨 영향 없음)
    votes = (L3["diff_raw"] > 0).groupby(L3["round_key"]).sum()
    n = len(votes)
    split = int(votes.isin([1, 2]).sum())
    unan = n - split
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.0), gridspec_kw={"width_ratios": [1.5, 1]})
    ax.barh([0], [unan], color=BLUE, height=0.55)
    ax.barh([0], [split], left=[unan], color=ORANGE, height=0.55)
    ax.text(unan / 2, 0, f"3명 모두 같은 선수\n{unan:,}라운드 ({100 * unan / n:.1f}%)", ha="center", va="center",
            color="white", fontsize=11.5, weight="bold")
    ax.text(unan + split / 2, 0, f"2 대 1\n{split:,}\n({100 * split / n:.1f}%)", ha="center", va="center",
            color="white", fontsize=10.5, weight="bold")
    ax.set_xlim(0, n)
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    ax.set_xlabel("라운드 수", color=MUTED)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.set_title(f"같은 라운드를 본 심판 3명이 승자를 다르게 고른 비율\n"
                 f"UFC 판정 경기 2014~2026, 세 심판 점수가 모두 있는 {n:,}라운드 (실제 데이터)",
                 fontsize=11, loc="left", color=INK)
    ax2.axis("off")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.text(0, 0.99, "읽는 법 — 예시 5라운드 (가상, A·B는 두 선수)", fontsize=10, color=MUTED, va="top")
    ax2.text(0.30, 0.86, "심판1   심판2   심판3", fontsize=8.5, color=MUTED, va="center")
    ex = [("A", "A", "A"), ("B", "B", "B"), ("A", "B", "A"), ("A", "A", "A"), ("B", "A", "B")]
    for i, r in enumerate(ex):
        y = 0.72 - i * 0.155
        ax2.text(0.02, y, f"라운드 {i + 1}", va="center", fontsize=9.5)
        for j, v in enumerate(r):
            c = RED if v == "A" else BLUE
            ax2.add_patch(FancyBboxPatch((0.30 + j * 0.135, y - 0.055), 0.10, 0.11,
                                         boxstyle="round,pad=0,rounding_size=0.02", fc=c, ec="none"))
            ax2.text(0.35 + j * 0.135, y, v, ha="center", va="center", color="white", fontsize=9, weight="bold")
        gal = len(set(r)) > 1
        ax2.text(0.76, y, "갈림" if gal else "일치", va="center", fontsize=9.5,
                 color=ORANGE if gal else MUTED, weight="bold" if gal else "normal")
    fig.tight_layout()
    save(fig, "01_라운드갈림_실제.png")
    note("01_라운드갈림_실제", f"L3 라운드 {n:,} / 갈림(2-1) {split:,} = {100 * split / n:.1f}% / "
                          f"전원일치 {unan:,} = {100 * unan / n:.1f}%")


def fig01_rr():
    fig, ax = blank(12, 4.8)
    ax.text(0.25, 0.96, "반복성 (repeatability)", ha="center", fontsize=12, weight="bold", color=INK)
    ax.text(0.25, 0.87, "같은 사람이 같은 것을 다시 재도 같은 값이 나오나", ha="center", fontsize=9.5, color=MUTED)
    box(ax, 0.07, 0.52, 0.16, 0.22, "심판 A\n1회차 채점", fc=T_BLUE)
    box(ax, 0.27, 0.52, 0.16, 0.22, "심판 A\n2회차 채점", fc=T_BLUE)
    ax.text(0.25, 0.44, "같은 라운드", ha="center", fontsize=9.5, color=MUTED)
    box(ax, 0.05, 0.07, 0.40, 0.25, "관측 불가\n심판은 한 라운드를 한 번만 채점한다\n(직접 재채점 실험은 제외하기로 결정)",
        fc=T_RED, ec=RED, size=9.8)
    ax.text(0.75, 0.96, "재현성 (reproducibility)", ha="center", fontsize=12, weight="bold", color=INK)
    ax.text(0.75, 0.87, "사람이 바뀌어도 같은 값이 나오나", ha="center", fontsize=9.5, color=MUTED)
    for j, nm in enumerate(["심판 A", "심판 B", "심판 C"]):
        box(ax, 0.565 + j * 0.13, 0.52, 0.11, 0.22, nm, fc=T_ORANGE)
    ax.text(0.75, 0.44, "같은 라운드", ha="center", fontsize=9.5, color=MUTED)
    box(ax, 0.55, 0.07, 0.40, 0.25, "관측 가능\n모든 라운드를 심판 3명이 동시에 채점한다\n→ 이 프로젝트가 재는 것",
        fc=T_GREEN, ec=GREEN, size=9.8)
    ax.plot([0.5, 0.5], [0.05, 0.92], color=LINE, lw=1)
    save(fig, "01_반복성_재현성.png")


def fig01_reference():
    fig, ax = blank(12, 4.8)
    ax.text(0.25, 0.96, "공장 — 정답(참값)이 있다", ha="center", fontsize=12, weight="bold", color=BLUE)
    ax.text(0.75, 0.96, "MMA 판정 — 정답이 없다", ha="center", fontsize=12, weight="bold", color=ORANGE)
    box(ax, 0.11, 0.66, 0.28, 0.15, "기준 블록 = 정확히 10.000mm\n(국가 표준으로 교정된 물건)", fc=T_BLUE, size=9.6)
    box(ax, 0.05, 0.38, 0.17, 0.14, "측정값 10.02", size=9.6)
    box(ax, 0.28, 0.38, 0.17, 0.14, "측정값 9.99", size=9.6)
    arrow(ax, 0.20, 0.66, 0.135, 0.525)
    arrow(ax, 0.30, 0.66, 0.365, 0.525)
    ax.text(0.25, 0.17, "① 정답과 비교 → 얼마나 '틀렸나' (정확도)\n② 측정자끼리 비교 → 얼마나 '흔들리나' (정밀도)",
            ha="center", fontsize=9.8, color=INK, linespacing=1.6)
    box(ax, 0.61, 0.66, 0.28, 0.15, "이 라운드의 '진짜 승자'?\n→ 누구도 확정할 수 없다", fc=T_RED, ec=RED, size=9.6)
    for j, (nm, v) in enumerate([("심판1", "A"), ("심판2", "A"), ("심판3", "B")]):
        box(ax, 0.545 + j * 0.15, 0.38, 0.11, 0.14, f"{nm}\n{v}", size=9.4)
    for j in range(2):
        arrow(ax, 0.657 + j * 0.15, 0.45, 0.693 + j * 0.15, 0.45, color=GREEN, style="<|-|>")
    ax.text(0.75, 0.17, "① 정답과 비교 → 불가능 (그래서 '오판정'이라 부를 수 없다)\n② 심판끼리 비교 → 가능 (흔들림 = '불안정성')",
            ha="center", fontsize=9.8, color=INK, linespacing=1.6)
    ax.plot([0.5, 0.5], [0.05, 0.92], color=LINE, lw=1)
    save(fig, "01_참값문제.png")


def fig01_layers():
    fig, ax = blank(12, 3.4)
    items = [("1층 · 진단", "관측 데이터로\n흔들림을 분해한다", "진행 → Phase 2 종결", T_ORANGE, INK, GREEN),
             ("2층 · 실험", "평가자를 모아\n직접 재채점 실험", "제외 (참가자 모집 불가)", "#ececec", MUTED, RED),
             ("3층 · 설계", "개선안을 설계하고\n시뮬레이션으로 검증", "필수 → Phase 3·4", T_GREEN, INK, GREEN)]
    for i, (h, t, s, c, col, sc) in enumerate(items):
        x = 0.03 + i * 0.33
        box(ax, x, 0.25, 0.28, 0.55, f"{h}\n\n{t}", fc=c, size=10.5, color=col)
        ax.text(x + 0.14, 0.10, s, ha="center", fontsize=9.5, color=sc, weight="bold")
    ax.text(0.03, 0.93, "프로젝트 3층 구조 — \"1층(진단)만 하면 졸업작품으로 부족하다\"는 판단에서 출발", fontsize=10.5,
            color=INK)
    save(fig, "01_3층구조.png")


# ══════════════════════════════════════════════════════════════════════════
# 02편 — 데이터 확보
# ══════════════════════════════════════════════════════════════════════════

PANEL = ROOT / "30_분석/출력/panel_judge_round.csv"
MATCH_LOG = ROOT / "30_분석/출력/match_log.csv"


def fig02_sum_trap():
    """경기 합산 점수가 라운드 불일치를 가리는 원리. 전부 가상 예시."""
    fig, ax = blank(12, 4.4)
    ax.text(0, 0.98, "합산 점수의 함정 (가상 예시)", fontsize=12.5, weight="bold", color=INK, va="top")
    cols = ["1R", "2R", "3R", "경기 총점"]
    xs = [0.30, 0.43, 0.56, 0.74]
    for x, c in zip(xs, cols):
        ax.text(x, 0.80, c, ha="center", fontsize=10.5, color=MUTED, weight="bold" if c == "경기 총점" else "normal")
    rows = [("심판 X", ["A 10-9", "B 10-9", "A 10-9"], "A 29-28"),
            ("심판 Y", ["B 10-9", "A 10-9", "A 10-9"], "A 29-28")]
    for i, (nm, rs, tot) in enumerate(rows):
        y = 0.60 - i * 0.20
        ax.text(0.08, y, nm, va="center", fontsize=11)
        for j, (x, r) in enumerate(zip(xs[:3], rs)):
            diff = rows[0][1][j][0] != rows[1][1][j][0]
            box(ax, x - 0.055, y - 0.07, 0.11, 0.14, r, fc=T_ORANGE if diff else BG,
                ec=ORANGE if diff else LINE, size=10)
        box(ax, xs[3] - 0.07, y - 0.07, 0.14, 0.14, tot, fc=T_BLUE, ec=BLUE, size=10.5, weight="bold")
    ax.text(0.43, 0.13, "라운드 단위: 1R·2R 두 라운드에서 의견이 갈렸다", ha="center", fontsize=10, color=ORANGE,
            weight="bold")
    ax.text(0.74, 0.13, "경기 단위: 완전히 일치", ha="center", fontsize=10, color=BLUE, weight="bold")
    ax.text(0.88, 0.50, "→ 갈림이\n   보이지 않는다", fontsize=10, color=INK, va="center")
    save(fig, "02_합산의함정.png")


def fig02_data_map():
    fig, ax = blank(14, 5.6)
    ax.text(0, 1.0, "데이터 지도 — 어디서 무엇을 가져와 어떻게 합쳤나", fontsize=12.5, weight="bold", color=INK, va="top")
    src = [
        ("SCORE CSV (2001~2021)\n경기 단위 합산 점수", "예비분석 전용\n(라운드 정보 없음)", "#ececec", MUTED),
        ("mmadecisions.com\n직접 수집 (9/7~9/9)", "라운드별 심판 점수\n심판 풀네임·고유 ID\n팬 라운드 분포 · 미디어 합산", T_ORANGE, INK),
        ("ufcstats.com 원천\nufc.stats (R 패키지, ~2026-03)\n→ scrape_ufc_stats (~2026-09)", "라운드별 객관 지표\n유효타·테이크다운·넉다운\n컨트롤 타임(새 소스만)", T_BLUE, INK),
    ]
    for i, (a, b, c, col) in enumerate(src):
        y = 0.70 - i * 0.29
        box(ax, 0.0, y, 0.25, 0.22, a, fc=c, size=9.6, color=col)
        arrow(ax, 0.255, y + 0.11, 0.30, y + 0.11)
        box(ax, 0.305, y, 0.22, 0.22, b, fc="white", size=9.4, color=col)
    arrow(ax, 0.53, 0.70 - 0.29 + 0.11, 0.60, 0.42, color=ORANGE)
    arrow(ax, 0.53, 0.70 - 0.58 + 0.11, 0.60, 0.36, color=BLUE)
    box(ax, 0.60, 0.27, 0.15, 0.24, "키 매칭\n날짜 + 선수명\n(공통 ID 없음)", fc=T_PURPLE, ec=PURPLE, size=10)
    arrow(ax, 0.755, 0.39, 0.80, 0.39, color=PURPLE)
    box(ax, 0.805, 0.24, 0.195, 0.30, "분석 패널\n심판 × 라운드\n한 행 = 한 심판이 매긴\n한 라운드 점수 + 그 라운드 지표",
        fc=T_GREEN, ec=GREEN, size=9.6)
    ax.text(0.90, 0.17, "Phase 2: 심판 점수만 사용\nPhase 3: 점수 + 지표 사용", ha="center", fontsize=9, color=MUTED,
            va="top")
    save(fig, "02_데이터지도.png")


def fig02_match_stages():
    m = pd.read_csv(MATCH_LOG)
    order = ["1_풀네임", "1.5_토큰집합", "2_성", "3_유사도", "4_한쪽고정", "실패"]
    label = {"1_풀네임": "1단계  풀네임 정확히 일치",
             "1.5_토큰집합": "1.5단계  이름 순서 무시 (Li Jingliang = Jingliang Li)",
             "2_성": "2단계  성(姓)만 일치",
             "3_유사도": "3단계  철자 유사도 (Ashmoz ≈ Ashmouz)",
             "4_한쪽고정": "4단계  한쪽 고정 + 소거법 (개명 대응)",
             "실패": "실패"}
    vc = m["매칭단계"].value_counts()
    cnt = [int(vc.get(k, 0)) for k in order]
    n = len(m)
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ys = list(range(len(order)))[::-1]
    colors = [BLUE, BLUE, BLUE, BLUE, BLUE, RED]
    ax.barh(ys, cnt, color=colors, height=0.6)
    for y, c, k in zip(ys, cnt, order):
        ax.text(c + n * 0.008, y, f"{c:,}건 ({100 * c / n:.1f}%)", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([label[k] for k in order], fontsize=9.8)
    ax.set_xlim(0, n * 1.08)
    ax.set_xlabel("판정 건수", color=MUTED)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    matched = n - cnt[-1]
    ax.set_title(f"키 매칭 단계별 결과 — 판정 {n:,}건 중 {matched:,}건 매칭 ({100 * matched / n:.1f}%)\n"
                 "현재 패널 기준(10/2 데이터 전환 후, 실제 데이터). 위 단계에서 못 붙은 것만 다음 단계로 내려간다",
                 fontsize=10.5, loc="left", color=INK)
    fig.tight_layout()
    save(fig, "02_키매칭_단계.png")
    note("02_키매칭_단계", " / ".join(f"{k} {c:,}" for k, c in zip(order, cnt)) +
         f" / 합계 {n:,}, 매칭 {matched:,} = {100 * matched / n:.1f}%")


def fig02_consistency():
    """키매칭.py 정합성 점검과 같은 정의: 심판×라운드 행, 지표 차가 0인 행 제외, 10-10은 b 쪽으로 셈."""
    p = pd.read_csv(PANEL)
    ja = p["score_a"] > p["score_b"]
    res = []
    for col, lab in [("significant_strikes_landed", "유효타"), ("takedown_successful", "테이크다운"),
                     ("knockdowns", "넉다운")]:
        d = p[col + "_a"] - p[col + "_b"]
        k = d != 0
        rate = float(((d[k] > 0) == ja[k]).mean())
        res.append((lab, rate, int(k.sum())))
    fig, ax = plt.subplots(figsize=(10, 4.0))
    xs = range(len(res))
    ax.bar(xs, [100 * r for _, r, _ in res], color=GREEN, width=0.55)
    ax.axhline(50, color=RED, lw=1.5, ls="--")
    ax.text(0.5, 52, "매칭이 엉망이면\n여기 근처 (50%)", ha="center", va="bottom", fontsize=9.5, color=RED)
    for x, (lab, r, n) in zip(xs, res):
        ax.text(x, 100 * r + 1.5, f"{100 * r:.1f}%", ha="center", fontsize=11, weight="bold", color=INK)
        ax.text(x, 4, f"{n:,}행", ha="center", fontsize=9, color="white")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{lab}\n더 많이 낸 선수" for lab, _, _ in res], fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_ylabel("그 라운드를 가져간 비율 (%)", color=MUTED)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title("붙인 데이터가 맞는지 확인 — 지표에서 앞선 선수가 심판 점수에서도 이겼나\n"
                 "현재 패널, 심판×라운드 행 기준, 지표가 같은 행은 제외 (실제 데이터)", fontsize=10.5, loc="left")
    fig.tight_layout()
    save(fig, "02_정합성검증.png")
    note("02_정합성검증", " / ".join(f"{lab} {100 * r:.1f}% ({n:,}행)" for lab, r, n in res))


# ══════════════════════════════════════════════════════════════════════════
# 03편 — 규정 분석
# ══════════════════════════════════════════════════════════════════════════

def fig03_rule_types():
    fig, ax = blank(13, 5.2)
    ax.text(0, 0.99, "규정이 바뀌면 무엇이 바뀌나 — 두 종류를 구분한다", fontsize=12.5, weight="bold", color=INK, va="top")
    box(ax, 0.02, 0.56, 0.30, 0.24, "채점 기준이 바뀜\n(무엇을 점수로 치는가)", fc=T_ORANGE, ec=ORANGE, size=10.5)
    box(ax, 0.02, 0.18, 0.30, 0.24, "경기 규칙이 바뀜\n(반칙·허용 기술 등)", fc=T_BLUE, ec=BLUE, size=10.5)
    arrow(ax, 0.33, 0.68, 0.40, 0.68)
    arrow(ax, 0.33, 0.30, 0.40, 0.30)
    box(ax, 0.41, 0.56, 0.24, 0.24, "측정시스템 자체가 바뀜\n= 자(ruler)가 바뀐 것", size=10)
    box(ax, 0.41, 0.18, 0.24, 0.24, "재는 대상(라운드)의\n성격이 바뀜", size=10)
    arrow(ax, 0.66, 0.68, 0.72, 0.68)
    arrow(ax, 0.66, 0.30, 0.72, 0.30)
    box(ax, 0.73, 0.56, 0.25, 0.24, "체제를 나누거나\n개입 효과를 검정", fc=T_ORANGE, ec=ORANGE, size=10, weight="bold")
    box(ax, 0.73, 0.18, 0.25, 0.24, "공변량으로 통제\n(나눌 이유 없음)", fc=T_BLUE, ec=BLUE, size=10, weight="bold")
    ax.text(0.855, 0.85, "예: 2017-01 시행 개정,\n2025-08 impact→damage", ha="center", fontsize=8.8, color=MUTED)
    ax.text(0.855, 0.06, "예: 2024-11 시행 개정 (12-6 엘보 허용 등)", ha="center", fontsize=8.8, color=MUTED)
    save(fig, "03_규정변경_두종류.png")


def _round_split_by_date():
    import mmadata as md
    raw = md.load(DATA)
    L3 = md.subset(raw, "L1", "L2", "L3")
    votes = (L3["diff_raw"] > 0).groupby(L3["round_key"]).sum()
    date = L3.groupby("round_key")["date"].first()
    return pd.DataFrame({"split": votes.isin([1, 2]).astype(int), "date": date})


def fig03_its_placebo():
    r = _round_split_by_date()
    q = r.groupby(r["date"].dt.to_period("Q")).agg(unan=("split", lambda s: 1 - s.mean()), n=("split", "size"))
    x = q.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.plot(x, 100 * q["unan"], color=MUTED, lw=1.2, marker="o", ms=3.5)
    real = pd.Timestamp("2017-01-01")
    ax.axvline(real, color=GREEN, lw=2.2)
    ax.text(real, 98.5, " 실제 개정 시행\n 2017-01", color=GREEN, fontsize=9.5, va="top", weight="bold")
    for d, lab in [("2015-07-01", "가짜 2015Q3"), ("2019-01-01", "가짜 2019Q1"), ("2022-01-01", "가짜 2022Q1")]:
        ax.axvline(pd.Timestamp(d), color=RED, lw=1.4, ls="--")
        ax.text(pd.Timestamp(d), 62.5, " " + lab, color=RED, fontsize=9, va="bottom")
    ax.set_ylim(60, 100)
    ax.set_ylabel("분기별 만장일치 라운드 비율 (%)", color=MUTED)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.set_title("위약 검정의 아이디어 — 개정이 없던 시점(빨간 점선)에 가짜 개입을 넣어도 '효과'가 나오면, 그 방법은 믿을 수 없다\n"
                 f"분기별 3-0 라운드 비율, 3인 완비 라운드 {len(r):,}개 (실제 데이터). 개입검정_2017.md와 표본 정의가 조금 달라 값이 정확히 같지는 않다",
                 fontsize=10, loc="left")
    fig.tight_layout()
    save(fig, "03_위약검정.png")
    note("03_위약검정", f"분기 {len(q)}개, 분기별 만장일치율 범위 {100 * q.unan.min():.1f}~{100 * q.unan.max():.1f}%, "
                     f"분기당 라운드 중앙값 {int(q.n.median())}")


def fig03_control_groups():
    """재검토2 §F와 같은 범주 정의. 다만 컨트롤 타임은 현재 패널의 control_time을 쓴다
    (재검토2는 외부 CSV를 성 키로 붙여 겹치는 라운드를 뺐으므로 표본이 다르다)."""
    r = _round_split_by_date()
    p = pd.read_csv(PANEL)
    p["round_key"] = p["decision_id"].astype(str) + "_R" + p["round"].astype(str)
    pr = p.drop_duplicates("round_key").set_index("round_key")
    pr = pr[pr.index.isin(r.index)].copy()
    pr["split"] = r["split"].reindex(pr.index)
    sd = pr["significant_strikes_landed_a"] - pr["significant_strikes_landed_b"]
    cd = pr["control_time_a"] - pr["control_time_b"]
    pr = pr[cd.notna()]
    sd, cd = sd[pr.index], cd[pr.index]
    bc, bs = cd.abs() >= 60, sd.abs() >= 5
    sg = np.sign(cd) * np.sign(sd)
    cats = [("정렬\n둘 다 크고 같은 쪽", bc & bs & (sg == 1), RED),
            ("타격만 큼\n컨트롤 차 60초 미만", bs & ~bc, GREEN),
            ("컨트롤만 큼\n유효타 차 5 미만", bc & ~bs, MUTED),
            ("충돌\n둘 다 크고 반대쪽", bc & bs & (sg == -1), ORANGE),
            ("둘 다 작음\n조용한 라운드", ~bc & ~bs, PURPLE)]
    rates = [(lab, float(pr["split"][m].mean()), int(m.sum()), c) for lab, m, c in cats]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    xs = range(len(rates))
    ax.bar(xs, [100 * v for _, v, _, _ in rates], color=[c for *_, c in rates], width=0.6)
    for x, (lab, v, n, c) in zip(xs, rates):
        ax.text(x, 100 * v + 1, f"{100 * v:.1f}%", ha="center", fontsize=11, weight="bold", color=INK)
        ax.text(x, 1.5, f"{n:,}라운드", ha="center", fontsize=8.8, color="white")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([lab for lab, *_ in rates], fontsize=9.5)
    ax.set_ylim(0, 50)
    ax.set_ylabel("갈린 라운드 비율 (%)", color=MUTED)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    c_, a_, t_ = rates[3][1], rates[0][1], rates[1][1]
    ax.text(0.01, 0.97, f"처음 비교 — 충돌 vs 정렬: {c_ / a_:.1f}배  (정렬은 가장 쉬운 라운드라 잘못된 비교군)",
            transform=ax.transAxes, fontsize=9.8, color=RED, va="top")
    ax.text(0.01, 0.89, f"맞는 비교 — 충돌 vs 타격만 큼: {c_ / t_:.1f}배  (유효타는 비슷하게 크고, 컨트롤만 '반대로 말하는지'가 다름)",
            transform=ax.transAxes, fontsize=9.8, color=GREEN, va="top", weight="bold")
    ax.set_title("유효타와 컨트롤 타임이 말하는 방향에 따른 라운드 갈림 비율\n"
                 f"현재 패널의 컨트롤 타임 사용, 3인 완비 {len(pr):,}라운드 (실제 데이터). 공식 수치는 본문 표 참고",
                 fontsize=10.5, loc="left")
    fig.tight_layout()
    save(fig, "03_컨트롤_비교군.png")
    note("03_컨트롤_비교군", " / ".join(f"{lab.splitlines()[0]} {100 * v:.1f}% ({n:,})" for lab, v, n, _ in rates) +
         f" / 전체 {len(pr):,}라운드")


# ══════════════════════════════════════════════════════════════════════════
# 04편 — 변동 분해
# ══════════════════════════════════════════════════════════════════════════

def _mom_vc(d: pd.DataFrame) -> dict:
    """재검토_2026-09-16.py의 mom_vc와 같은 일원배치 적률법 (라운드 = 집단)."""
    g = d.groupby("round_key")["d"]
    n_i = g.size()
    within = g.var(ddof=1)
    s2_e = (within * (n_i - 1)).sum() / (n_i - 1).sum()
    grand = d["d"].mean()
    k = len(n_i)
    ms_b = (n_i * (g.mean() - grand) ** 2).sum() / (k - 1)
    n0 = (n_i.sum() - (n_i ** 2).sum() / n_i.sum()) / (k - 1)
    s2_r = max((ms_b - s2_e) / n0, 0.0)
    return {"e": s2_e, "r": s2_r, "grr": 100 * np.sqrt(s2_e / (s2_e + s2_r))}


def fig04_variance_concept():
    rng = np.random.default_rng(7)
    true = np.array([-1.6, -0.9, -0.3, 0.2, 0.7, 1.3, 1.9])
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for i, t in enumerate(true):
        ys = t + rng.normal(0, 0.35, 3)
        ax.scatter([i] * 3, ys, s=55, color=ORANGE, zorder=3, edgecolor="white")
        ax.plot([i - 0.25, i + 0.25], [ys.mean()] * 2, color=INK, lw=2)
        ax.plot([i, i], [ys.min(), ys.max()], color=ORANGE, lw=1, alpha=0.6)
    ax.plot(range(len(true)), true, color=BLUE, lw=1.2, ls="--", alpha=0.7)
    ax.set_xticks(range(len(true)))
    ax.set_xticklabels([f"라운드 {i + 1}" for i in range(len(true))])
    ax.set_ylabel("점수 (가상 연속값)", color=MUTED)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.text(0.01, 0.97, "파란 점선: 라운드끼리 원래 다른 정도  →  부품 변동 (σ²_부품)", transform=ax.transAxes,
            color=BLUE, fontsize=10, va="top", weight="bold")
    ax.text(0.01, 0.88, "주황 점 3개의 흩어짐: 같은 라운드를 본 심판 3명이 다르게 매긴 정도  →  측정 변동 (σ²_측정)",
            transform=ax.transAxes, color=ORANGE, fontsize=10, va="top", weight="bold")
    ax.text(0.01, 0.79, "검은 막대: 그 라운드에서 심판 3명 점수의 평균", transform=ax.transAxes, color=INK, fontsize=10,
            va="top")
    ax.set_title("분산 분해의 아이디어 (가상 예시) — 전체 흩어짐 = 부품 변동 + 측정 변동", fontsize=11, loc="left")
    fig.tight_layout()
    save(fig, "04_분산분해_개념.png")


def fig04_design():
    import mmadata as md
    raw = md.subset(md.load(DATA), "L1")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})
    # 왼쪽: 교과서 설계 (개념)
    grid = np.ones((5, 10))
    a1.imshow(grid, cmap=matplotlib.colors.ListedColormap([BLUE]), aspect="auto")
    a1.set_xticks(range(10))
    a1.set_xticklabels([f"{i + 1}" for i in range(10)], fontsize=8)
    a1.set_yticks(range(5))
    a1.set_yticklabels([f"측정자 {c}" for c in "ABCDE"], fontsize=9)
    a1.set_xlabel("부품 번호", color=MUTED)
    a1.set_title("교과서 Gage R&R (개념)\n모든 측정자가 모든 부품을 잰다", fontsize=10.5, loc="left")
    # 오른쪽: 실제 데이터 일부
    rng = np.random.default_rng(20261013)
    rounds = rng.choice(raw["round_key"].unique(), 40, replace=False)
    sub = raw[raw["round_key"].isin(rounds)]
    judges = sub["judge_id"].unique()
    m = pd.crosstab(sub["judge_id"], sub["round_key"]).reindex(columns=rounds).fillna(0).clip(0, 1)
    m = m.loc[m.sum(axis=1).sort_values(ascending=False).index]
    a2.imshow(m.values, cmap=matplotlib.colors.ListedColormap(["#f1f2f4", ORANGE]), aspect="auto",
              interpolation="nearest")
    a2.set_xticks([])
    a2.set_yticks([])
    a2.set_xlabel(f"무작위로 뽑은 라운드 40개", color=MUTED)
    a2.set_ylabel(f"그 라운드를 채점한 심판 {len(judges)}명", color=MUTED)
    fill = 100 * m.values.mean()
    a2.set_title(f"실제 MMA 데이터 (일부, 실제 데이터)\n칸의 {fill:.0f}%만 채워져 있다 — 라운드마다 357명 중 3명만 채점",
                 fontsize=10.5, loc="left")
    fig.tight_layout()
    save(fig, "04_설계구조.png")
    note("04_설계구조", f"표본 라운드 40개 × 심판 {len(judges)}명, 채워진 칸 {fill:.1f}% "
                     f"(전체 심판 {raw['judge_id'].nunique()}명, 라운드당 심판 3명)")


def fig04_label_accident():
    import mmadata as md
    base = md.subset(md.load(DATA), "L1")
    res = {h: _mom_vc(md.orient(base, how=h)) for h in ("as_is", "random")}
    lab = {"as_is": "이긴 쪽 = 항상 a\n(9/9까지의 방식)", "random": "경기마다 동전 던지기\n(9/11 수정)"}
    fig, ax = plt.subplots(figsize=(11, 4.6))
    xs = np.arange(2)
    w = 0.34
    parts = [res[h]["r"] for h in ("as_is", "random")]
    errs = [res[h]["e"] for h in ("as_is", "random")]
    ax.bar(xs - w / 2, parts, w, color=BLUE, label="σ²_부품 (분모 쪽)")
    ax.bar(xs + w / 2, errs, w, color=ORANGE, label="σ²_측정 (분자)")
    for x, pv, ev, h in zip(xs, parts, errs, ("as_is", "random")):
        ax.text(x - w / 2, pv + 0.02, f"{pv:.3f}", ha="center", fontsize=10, color=INK)
        ax.text(x + w / 2, ev + 0.02, f"{ev:.3f}", ha="center", fontsize=10, color=INK)
        ax.text(x, 0.97, f"%GRR {res[h]['grr']:.1f}%", ha="center", fontsize=12, weight="bold",
                color=RED if h == "as_is" else INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([lab[h] for h in ("as_is", "random")], fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("분산", color=MUTED)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.set_title("라벨 사고 — 측정 변동(주황)은 그대로인데, 라벨 붙이는 방식만 바꿔도 부품 변동(파랑)과 %GRR이 바뀐다\n"
                 f"적률법 재계산, 날짜 있는 심판×라운드 {len(base):,}행 (실제 데이터)", fontsize=10.5, loc="left")
    fig.tight_layout()
    save(fig, "04_라벨사고.png")
    note("04_라벨사고", " / ".join(f"{h}: σ²_부품 {res[h]['r']:.4f}, σ²_측정 {res[h]['e']:.4f}, %GRR {res[h]['grr']:.1f}%"
                                  for h in ("as_is", "random")) + f" / {len(base):,}행")


def fig04_reexpress():
    import mmadata as md
    L3 = md.subset(md.load(DATA), "L1", "L2", "L3")
    votes = (L3["diff_raw"] > 0).groupby(L3["round_key"]).sum()
    wv = L3.groupby("round_key")["diff_raw"].var(ddof=1)
    is_split = votes.isin([1, 2])
    v_u, v_s, p = float(wv[~is_split].mean()), float(wv[is_split].mean()), float(is_split.mean())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.3]})
    a1.bar([0, 1], [v_u, v_s], color=[BLUE, ORANGE], width=0.55)
    for x, v in zip([0, 1], [v_u, v_s]):
        a1.text(x, v + 0.03, f"{v:.3f}", ha="center", fontsize=11, weight="bold")
    a1.set_xticks([0, 1])
    a1.set_xticklabels(["3-0 일치 라운드", "2-1 갈린 라운드"])
    a1.set_ylabel("라운드 안 점수 분산", color=MUTED)
    a1.set_ylim(0, 1.6)
    for sp in ["top", "right"]:
        a1.spines[sp].set_visible(False)
    a1.set_title("라운드 안 흩어짐은 사실상 '갈렸나/안 갈렸나' 둘 중 하나\n(+1, +1, −1이면 분산은 정확히 1.333)", fontsize=10.5,
                 loc="left")
    a2.axis("off")
    a2.set_xlim(0, 1)
    a2.set_ylim(0, 1)
    lines = [("σ²_측정  ≈  갈린 비율 × 1.333  +  (10-8 등 작은 기여)", INK, "bold"),
             (f"          ≈  {p:.3f} × 1.333  =  {p * 1.333:.3f}   (실측은 0.31 안팎)", INK, "normal"),
             ("", INK, "normal"),
             ("→ %GRR의 분자는 '갈린 라운드 22.1%'를 다른 모양으로 쓴 것", ORANGE, "bold"),
             ("→ 분모(σ²_부품)는 점수가 거의 ±1이라 심판이 완벽해도 1 근처", BLUE, "bold"),
             ("", INK, "normal"),
             ("그래서 %GRR은 22.1%보다 새로 알려주는 게 없고,", INK, "normal"),
             ("오히려 라벨 규약에 따라 값이 흔들린다 → 내린다", RED, "bold")]
    for i, (t, c, wgt) in enumerate(lines):
        a2.text(0.02, 0.92 - i * 0.115, t, fontsize=10.5, color=c, weight=wgt, va="top")
    fig.suptitle(f"%GRR이 22.1%의 재표현인 이유 — 3인 완비 {len(votes):,}라운드 (실제 데이터)", x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout()
    save(fig, "04_GRR_재표현.png")
    note("04_GRR_재표현", f"라운드 안 분산 평균: 일치 {v_u:.3f} / 갈림 {v_s:.3f}, 갈림 비율 {p:.3f}, × 1.333 = {p * 1.333:.3f}")


# ══════════════════════════════════════════════════════════════════════════
# 05편 — 심판 개인차
# ══════════════════════════════════════════════════════════════════════════

def fig05_rasch_design():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    rng = np.random.default_rng(3)
    # 체조·논술: 채점자 6명이 문항 8개를 모두 채점
    m1 = np.ones((6, 8))
    a1.imshow(m1, cmap=matplotlib.colors.ListedColormap([BLUE]), aspect="auto")
    a1.set_xticks(range(8))
    a1.set_xticklabels([f"{i + 1}" for i in range(8)], fontsize=8)
    a1.set_yticks(range(6))
    a1.set_yticklabels([f"채점자 {i + 1}" for i in range(6)], fontsize=8.5)
    a1.set_xlabel("공통 문항 (예: 같은 답안지)", color=MUTED)
    a1.set_title("체조·논술 채점 (개념)\n여러 채점자가 같은 문항을 겹쳐 채점 → 문항 난이도와 채점자 성향을 서로 분리 가능",
                 fontsize=10, loc="left")
    # MMA: 라운드마다 다른 3명, 겹침 거의 없음
    nR, nJ = 12, 18
    m2 = np.zeros((nJ, nR))
    for r in range(nR):
        js = rng.choice(nJ, 3, replace=False)
        m2[js, r] = 1
    a2.imshow(m2, cmap=matplotlib.colors.ListedColormap(["#f1f2f4", ORANGE]), aspect="auto", interpolation="nearest")
    a2.set_xticks(range(nR))
    a2.set_xticklabels([f"{i + 1}" for i in range(nR)], fontsize=8)
    a2.set_yticks([])
    a2.set_xlabel("라운드 (각 라운드마다 난이도 파라미터 1개)", color=MUTED)
    a2.set_ylabel("심판", color=MUTED)
    a2.set_title("MMA (개념)\n라운드마다 다른 심판 3명뿐 → 난이도 파라미터 1개가 관측 3개를 '외워 버린다'",
                 fontsize=10, loc="left")
    fig.tight_layout()
    save(fig, "05_라쉬_설계차이.png")


def _split_rounds():
    """L3 갈린 라운드(2-1): 라운드별 심판 3명과 소수의견 심판."""
    import mmadata as md
    L3 = md.subset(md.load(DATA), "L1", "L2", "L3")
    L3 = L3.assign(win=(L3["diff_raw"] > 0).astype(int))
    v = L3.groupby("round_key")["win"].transform("sum")
    sp = L3[v.isin([1, 2])].copy()
    maj = (sp.groupby("round_key")["win"].transform("sum") >= 2).astype(int)
    sp["minority"] = (sp["win"] != maj).astype(int)
    return sp


def fig05_permutation():
    sp = _split_rounds()
    agg = sp.groupby("judge_id")["minority"].agg(["size", "sum"])
    main = agg[agg["size"] >= 25]
    rate = main["sum"] / main["size"]
    obs = float(rate.std(ddof=1))
    codes = {j: i for i, j in enumerate(main.index)}
    arr = np.stack([g.to_numpy() for _, g in sp.sort_values("round_key").groupby("round_key")["judge_id"]])
    rng = np.random.default_rng(20260909)
    nperm = 4000
    cm = np.vectorize(lambda j: codes.get(j, -1))(arr)
    denom = main["size"].to_numpy()
    null = np.empty(nperm)
    for b in range(nperm):
        pick = cm[np.arange(len(cm)), rng.integers(3, size=len(cm))]
        pick = pick[pick >= 0]
        null[b] = (np.bincount(pick, minlength=len(main)) / denom).std(ddof=1)
    pval = float((null >= obs).mean())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
    srt = rate.sort_values()
    a1.scatter(100 * srt.values, range(len(srt)), color=ORANGE, s=22, zorder=3)
    a1.axvline(100 / 3, color=INK, lw=1.2, ls="--")
    a1.text(100 / 3, len(srt) + 0.3, " 모두 같다면 33.3%", fontsize=9, color=INK)
    a1.set_yticks([])
    a1.set_xlabel("갈린 라운드에서 소수의견이 된 비율 (%)", color=MUTED)
    a1.set_ylabel(f"심판 {len(srt)}명 (갈린 라운드 25개 이상)", color=MUTED)
    for sp_ in ["top", "right"]:
        a1.spines[sp_].set_visible(False)
    a1.set_title("① 심판별 소수의견 비율 — 흩어져 보이긴 한다", fontsize=10.5, loc="left")
    a2.hist(null, bins=45, color="#c9d6ea", edgecolor="white")
    a2.axvline(obs, color=RED, lw=2)
    a2.text(obs, a2.get_ylim()[1] * 0.92, f"  실제 흩어짐 {obs:.4f}\n  p = {pval:.3f}", color=RED, fontsize=10, va="top")
    a2.set_xlabel("심판별 비율의 표준편차", color=MUTED)
    a2.set_ylabel("횟수", color=MUTED)
    for sp_ in ["top", "right"]:
        a2.spines[sp_].set_visible(False)
    a2.set_title(f"② 소수의견 딱지를 무작위로 {nperm:,}번 다시 붙였을 때의 흩어짐\n   실제 값이 '우연 범위' 안에 들어 있다",
                 fontsize=10.5, loc="left")
    fig.suptitle(f"순열검정 — 갈린 라운드 {len(arr):,}개 (실제 데이터)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "05_순열검정.png")
    note("05_순열검정", f"갈린 라운드 {len(arr):,} / 대상 심판 {len(main)}명 / 관측 SD {obs:.4f} / "
                      f"우연 중앙값 {np.median(null):.4f} / p = {pval:.3f} (순열 {nperm:,}회, 시드 20260909)")


def fig05_judge_vs_round():
    sp = _split_rounds()
    agg = sp.groupby("judge_id")["minority"].agg(["size", "sum"])
    main = agg[agg["size"] >= 25]
    jr = (main["sum"] / main["size"])
    r = _round_split_by_date()
    p = pd.read_csv(PANEL)
    p["round_key"] = p["decision_id"].astype(str) + "_R" + p["round"].astype(str)
    pr = p.drop_duplicates("round_key").set_index("round_key")
    pr = pr[pr.index.isin(r.index)]
    sd = (pr["significant_strikes_landed_a"] - pr["significant_strikes_landed_b"]).abs()
    st = pr["significant_strikes_landed_a"] + pr["significant_strikes_landed_b"]
    close = (sd / st.replace(0, np.nan)).dropna()
    tier = pd.qcut(close, 3, labels=["접전", "중간", "일방적"])
    rates = r["split"].reindex(close.index).groupby(tier, observed=True).mean()
    fig, a2 = plt.subplots(figsize=(9, 4.4))
    a2.bar(range(3), [100 * rates[k] for k in ["일방적", "중간", "접전"]], color=[BLUE, MUTED, ORANGE], width=0.55)
    for i, k in enumerate(["일방적", "중간", "접전"]):
        a2.text(i, 100 * rates[k] + 1, f"{100 * rates[k]:.1f}%", ha="center", fontsize=11, weight="bold")
    a2.set_xticks(range(3))
    a2.set_xticklabels(["일방적 라운드", "중간", "접전 라운드"])
    a2.set_ylim(0, 45)
    a2.set_ylabel("갈린 라운드 비율 (%)", color=MUTED)
    a2.set_title(f"라운드 난이도별 갈림 — 접전이 일방적의 {rates['접전'] / rates['일방적']:.1f}배\n"
                 f"난이도 = 유효타 차 ÷ 유효타 합 (심판 결과와 무관한 축), 3인 완비 {len(close):,}라운드 (실제 데이터)",
                 fontsize=10.5, loc="left")
    for sp_ in ["top", "right"]:
        a2.spines[sp_].set_visible(False)
    fig.tight_layout()
    save(fig, "05_심판vs라운드.png")
    note("05_심판vs라운드", f"심판 {len(jr)}명 소수의견 비율 범위 {100 * jr.min():.1f}~{100 * jr.max():.1f}% / "
                          "난이도별 갈림 " + " / ".join(f"{k} {100 * rates[k]:.1f}%" for k in ["일방적", "중간", "접전"]) +
                          f" ({len(close):,}라운드)")


PARTS = {
    "00": [fig00_timeline, fig00_story],
    "01": [fig01_mapping, fig01_split_real, fig01_rr, fig01_reference, fig01_layers],
    "02": [fig02_sum_trap, fig02_data_map, fig02_match_stages, fig02_consistency],
    "03": [fig03_rule_types, fig03_its_placebo, fig03_control_groups],
    "04": [fig04_variance_concept, fig04_design, fig04_label_accident, fig04_reexpress],
    "05": [fig05_rasch_design, fig05_permutation, fig05_judge_vs_round],
}


def write_log():
    p = OUT / "_그림수치.md"
    rows: dict[str, str] = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("| ") and not line.startswith("| 그림 |"):
                parts = [c.strip() for c in line.strip("|").split("|", 1)]
                if len(parts) == 2:
                    rows[parts[0]] = parts[1]
    rows.update(LOG)
    head = ["---", "title: 설명서 그림 수치 (자동 생성)", "---", "",
            "# 설명서 그림에 찍힌 수치", "",
            "`30_분석/설명서_그림.py`가 자동으로 쓴다. 손으로 고치지 않는다.", "",
            "| 그림 | 수치 |", "|---|---|"]
    body = [f"| {k} | {v} |" for k, v in sorted(rows.items())]
    p.write_text("\n".join(head + body) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=list(PARTS))
    a = ap.parse_args()
    for part in a.part:
        for f in PARTS[part]:
            f()
    write_log()
