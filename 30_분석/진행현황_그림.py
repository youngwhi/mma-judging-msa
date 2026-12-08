"""
진행현황_그림.py — 교수님 보고용 진행 현황 한 장 (로드맵 §3 의 주 배분 기준)

    python 30_분석/진행현황_그림.py --week 5 --out 40_산출물/보고서/그림/진행현황_2026-10-02.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

# (이름, 계획 주 수, 상태) — 로드맵 §3. 상태: done / now / todo
PHASES = [
    ("Phase 0  주제 확정",               1, "done"),
    ("Phase 1  데이터 파이프라인",       3, "done"),
    ("Phase 2  불안정성 진단",           3, "done"),
    ("Phase 3  불일치의 설명·일반화",    3, "done"),
    ("Phase 4  부분식별 (축소)",         3, "done"),
    ("Phase 5  검증·문서화",             2, "now"),
    ("버퍼",                             1, "todo"),
]
STEPS_DONE = [
    "2차 피드백 7항목 처리 · 범위 축소 (설명·일반화)",
    "검토용 패키지 (흐름표 · ID · 독립 재계산 · OOF)",
    "기준선 사다리 5층 · 심판 간 · 시기 간 일반화",
    "부분식별 경계 (라운드 · 경기 · 층화) · 쌍 일치율 검정",
    "검정력 명세 · 결과 민감 구분 · 정정 배너 · 재현 실행기",
]
STEPS_NEXT = [
    "3회차 피드백 반영 → 2024+ 홀드아웃 1회 개봉",
    "Phase 5  대시보드(진단·설명 화면) · 저장소 정리",
    "최종 보고서 · 발표",
]
COL = {"done": "#2f6f8f", "now": "#d9822b", "todo": "#c9ced6"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, required=True, help="현재 학기 주차")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    fig = plt.figure(figsize=(11, 6.4), dpi=160)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.72], hspace=0.5)

    # ── 위: 주차 타임라인 ────────────────────────────────────────────
    ax = fig.add_subplot(gs[0])
    start = 0
    for i, (name, w, st) in enumerate(PHASES):
        y = len(PHASES) - 1 - i
        ax.barh(y, w, left=start, height=0.62, color=COL[st], edgecolor="white", linewidth=1.2)
        label = {"done": "완료", "now": "진행 중", "todo": "예정"}[st]
        ax.text(start + w / 2, y, label, ha="center", va="center", fontsize=9,
                color="white" if st != "todo" else "#555", fontweight="bold")
        ax.text(-0.3, y, name, ha="right", va="center", fontsize=10.5)
        start += w
    total = start
    ax.axvline(a.week, color="#b22222", linestyle="--", linewidth=1.6)
    ax.text(a.week + 0.12, len(PHASES) - 0.95, f"현재 {a.week}주차", color="#b22222",
            fontsize=10, fontweight="bold", va="top")
    ax.set_xlim(0, total)
    ax.set_xticks(range(0, total + 1, 2))
    ax.set_xticklabels([f"{t}주" for t in range(0, total + 1, 2)], fontsize=9)
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(PHASES) + 0.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("프로젝트 진행 현황 — 16주 로드맵 기준", fontsize=13, fontweight="bold", loc="left", pad=8)
    ax.text(0, len(PHASES) - 0.1,
            "막대 = 로드맵의 계획 주 수. Phase 3·4 는 2차 피드백(10/18)으로 설명·일반화와 부분식별로 축소해 10/21 종결. 홀드아웃은 3회차 피드백 뒤 개봉.",
            fontsize=8.6, color="#444", va="bottom")

    # ── 아래: 완료/다음 단계 ────────────────────────────────────────
    bx = fig.add_subplot(gs[1])
    bx.axis("off")
    bx.set_xlim(0, 1); bx.set_ylim(0, 1)
    bx.text(0.0, 1.0, "지금까지 한 것", fontsize=11.5, fontweight="bold", color=COL["done"], va="top")
    for k, s in enumerate(STEPS_DONE):
        bx.text(0.0, 0.82 - k * 0.17, "●  " + s, fontsize=9.6, va="top", color="#222")
    bx.text(0.56, 1.0, "다음 단계", fontsize=11.5, fontweight="bold", color=COL["now"], va="top")
    for k, s in enumerate(STEPS_NEXT):
        bx.text(0.56, 0.82 - k * 0.17, "→  " + s, fontsize=9.6, va="top", color="#222")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight", facecolor="white")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
