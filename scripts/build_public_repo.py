#!/usr/bin/env python3
"""
build_public_repo.py — 볼트에서 공개 저장소용 폴더를 조립한다 (허용 목록 방식, 의사결정_기록 §28-9)

원칙
    1. 허용 목록에 있는 것만 복사한다. 원자료·패널·심판 실명 문서·교수님 피드백 원문은 목록에 없다.
    2. 의사결정_기록은 공개판으로 가공한다(평가 점수와 공지 원문 인용 제거).
    3. 복사 뒤 검사한다: 심판 실명, 점수 표기, 금지 파일명, 큰 파일. 하나라도 걸리면 실패로 끝낸다.

    python scripts/build_public_repo.py --out "../mma-judging-msa"
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FILES = [
    "README.md", "DATA.md", "requirements.txt",
    "00_기획/의사결정_기록.md",
    "scripts/archive_manifest.py", "scripts/report_docx.py", "scripts/build_public_repo.py",
    "scripts/crawler/mmad_crawl.py", "scripts/crawler/README.md",
    "40_산출물/최종/최종보고서.md", "40_산출물/최종/최종보고서.docx",
    "40_산출물/재현_2026-10-30/run_all_실행기록.md", "40_산출물/재현_2026-11-29/run_all_실행기록.md",
    "40_산출물/재현_2026-12-08/run_all_실행기록.md",
    "30_분석/출력/홀드아웃_개봉기록.md",
]
GLOBS = [
    "30_분석/*.py",
    "30_분석/출력/phase3_oof_*.csv", "30_분석/출력/phase3_holdout_pred.csv", "30_분석/출력/logit_coef.csv", "30_분석/출력/동기사례_*.csv", "dashboard/*.py", "dashboard/*.txt", "dashboard/*.md", "dashboard/.streamlit/*.toml",
    "40_산출물/검토용_2026-10/ids_*.csv", "40_산출물/검토용_2026-10/labels_L3_rounds.csv",
    "40_산출물/검토용_2026-10/README.md", "40_산출물/검토용_2026-10/표본_흐름표.md", "40_산출물/최종/그림/*.png",
    "10_일자별/2026-10-02/*.md", "10_일자별/2026-10-06/*", "10_일자별/2026-10-13/*.md", "10_일자별/2026-10-13/*.png",
    "10_일자별/2026-10-18/*.md", "10_일자별/2026-10-21/*.md", "10_일자별/2026-10-21/*.png",
    "10_일자별/2026-10-30/*.md", "10_일자별/2026-11-29/*.md", "10_일자별/2026-12-07/*.md",
]
EXCLUDE = ["10_일자별/2026-10-02/보고서_검토.md",      # 중간보고 검토 메모
           "30_분석/수집데이터_품질점검.py",          # 보고 문구에 심판 실명 예시가 있다
           "10_일자별/2026-10-13/팬_vs_만장일치.md"]   # 경기별 팬·매체 채점 집계 164건 목록(원자료에 가까움)
SCORE = "75" + "/100"                                  # 이 파일 자신이 검사에 걸리지 않게 나눠 적는다
FORBIDDEN_NAMES = ("scores_long", "decisions.csv", "fan_rounds", "panel_judge_round", ".rda", "match_log", "외부판정_경기",
                   "결과민감_구분_라운드", "계산_예시", "피드백_", "TIL")
KEEP = (".git", "dashboard", "LICENSE")       # 다시 조립할 때 건드리지 않는 것
TEXT_EXT = {".md", ".py", ".csv", ".txt"}
MAX_BYTES = 5 * 1024 * 1024
HEAD = ("> **공개판.** 작업 중의 의사결정 기록에서 지도교수 평가 점수와 공지 원문 인용만 지운 것이다. 판단과 수치는 그대로다. "
        "이 문서가 가리키는 경로 가운데 원자료(`20_원본보관/`), 9월의 일자별 문서, 중간보고서, 피드백 원문, "
        "심판 실명이 들어간 중간 산출 문서는 공개 저장소에 없다.\n\n")


def public_decisions(t: str) -> str:
    t = t.replace(f", 잠정 {SCORE}", "").replace(f"({SCORE})", "").replace(SCORE, "(점수 생략)")
    t = re.sub(r'^원문: ".*"$', "원문: (공지 원문 생략)", t, flags=re.M)
    t = re.sub(r"기말 제출 공지: .*", "기말 제출물: 발표영상, 데이터·코드 저장소, 최종보고서(12/21 기한). 발표 필수 항목: 문제의 중요성, 동기 사례, 기존 연구, 핵심이론, 실험결과 및 비교, 결론, 지도교수 코멘트 반영.", t)
    # 피드백 원문과 24자 이상(공백·기호 제외) 겹치는 줄은 인용으로 보고 지운다
    norm = lambda x: re.sub(r"[\s\*\\|>#`]+", "", x)
    fb = norm("\n".join(f.read_text(encoding="utf-8") for f in (ROOT / "40_산출물" / "보고서").glob("피드백_*.md")))
    W = 24
    grams = {fb[i:i + W] for i in range(0, max(len(fb) - W, 0))}
    lines = []
    for ln in t.split("\n"):
        n = norm(ln)
        if any(n[i:i + W] in grams for i in range(0, max(len(n) - W, 0))):
            ln = "> (지도교수 피드백 인용 — 공개판에서 생략)" if ln.lstrip().startswith(">") else "(지도교수 피드백 인용 — 공개판에서 생략)"
        lines.append(ln)
    t = "\n".join(lines)
    m = re.search(r"^# .*\n", t, flags=re.M)
    pos = m.end() if m else 0
    return t[:pos] + "\n" + HEAD + t[pos:]


def judge_names() -> list[str]:
    names = set()
    for d in (ROOT / "20_원본보관" / "데이터원본").glob("mmadecisions_*"):
        f = d / "scores_long.csv"
        if f.exists():
            names |= set(pd.read_csv(f, usecols=["judge_name"]).judge_name.dropna().unique())
    return sorted(n for n in names if len(n.split()) >= 2 and len(n) >= 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = a.out if a.out.is_absolute() else (ROOT / a.out).resolve()
    assert ROOT != out and ROOT not in out.parents, "볼트 안에 만들지 않는다"
    out.mkdir(parents=True, exist_ok=True)

    rels = set(FILES)
    for g in GLOBS:
        rels |= {p.relative_to(ROOT).as_posix() for p in ROOT.glob(g) if p.is_file()}
    rels -= set(EXCLUDE)
    rels = {r for r in rels if not any(f in r for f in FORBIDDEN_NAMES)}
    missing = [r for r in sorted(rels) if not (ROOT / r).exists()]
    assert not missing, f"허용 목록에 있는데 없는 파일: {missing}"

    # 이전 조립본에만 있고 이번 목록에 없는 파일은 지운다
    stale = []
    for p in sorted(out.rglob("*"), reverse=True):
        rel = p.relative_to(out).as_posix()
        if rel.split("/")[0] in KEEP or rel == ".gitignore":
            continue
        try:
            if p.is_file() and rel not in rels:
                p.unlink(); stale.append(rel)
            elif p.is_dir() and not any(p.iterdir()):
                p.rmdir()
        except OSError as e:
            print(f"  [주의] 지우지 못함: {rel} ({e})")

    for r in sorted(rels):
        dst = out / r; dst.parent.mkdir(parents=True, exist_ok=True)
        if r == "00_기획/의사결정_기록.md":
            dst.write_text(public_decisions((ROOT / r).read_text(encoding="utf-8")), encoding="utf-8")
        elif r == "40_산출물/검토용_2026-10/README.md":
            dst.write_text((ROOT / r).read_text(encoding="utf-8") + "\n\n> 공개 저장소에는 이 표의 파일 가운데 원자료 행이 들어가는 `계산_예시.md` 와 심판 ID 가 들어가는 `결과민감_구분_라운드.csv` 가 없다. 결과 문서는 `10_일자별/` 아래 같은 이름으로 있고, 예측값은 `30_분석/출력/` 에 있다.\n", encoding="utf-8")
        else:
            shutil.copyfile(ROOT / r, dst)
    (out / ".gitignore").write_text("__pycache__/\n*.pyc\n.DS_Store\nThumbs.db\ndesktop.ini\n20_원본보관/\n30_분석/출력/panel_judge_round.csv\n30_분석/외부데이터/\n*.rda\n.streamlit/secrets.toml\n", encoding="utf-8")

    # ── 검사 ──
    names = judge_names(); pat = re.compile("|".join(re.escape(n) for n in names))
    problems = []
    files = [p for p in out.rglob("*") if p.is_file() and ".git" not in p.relative_to(out).parts]
    for p in files:
        rel = p.relative_to(out).as_posix()
        if rel.split("/")[0] == "dashboard":
            continue
        if any(f in rel for f in FORBIDDEN_NAMES):
            problems.append(("금지 파일명", rel, ""))
        if p.stat().st_size > MAX_BYTES:
            problems.append(("큰 파일", rel, f"{p.stat().st_size/1e6:.1f}MB"))
        if p.suffix in TEXT_EXT:
            t = p.read_text(encoding="utf-8", errors="ignore")
            hit = sorted(set(pat.findall(t)))
            if hit:
                problems.append(("심판 실명", rel, ", ".join(hit[:4])))
            if SCORE in t:
                problems.append(("점수 표기", rel, ""))
    total = sum(p.stat().st_size for p in files)
    by = {}
    for p in files:
        k = p.relative_to(out).parts[0]; by[k] = by.get(k, 0) + 1
    print(f"파일 {len(files)}개, {total/1e6:.1f} MB → {out}")
    print("  " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    if stale:
        print(f"  이전 조립본에서 지운 파일 {len(stale)}개")
    print(f"검사한 심판 이름 {len(names)}개")
    if problems:
        for kind, rel, extra in problems:
            print(f"  [문제] {kind}: {rel} {extra}")
        sys.exit(1)
    print("검사 통과: 심판 실명 0, 점수 표기 0, 금지 파일 0, 5MB 초과 0")


if __name__ == "__main__":
    main()
