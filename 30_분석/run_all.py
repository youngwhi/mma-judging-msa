#!/usr/bin/env python3
"""
run_all.py — 현재 확정 결과를 만드는 스크립트를 정해진 순서로 한 번에 돌리는 재현 실행기 (Phase 5).

무엇을: 원본(20_원본보관) + 현재 패널(30_분석/출력/panel_judge_round.csv) 에서 10_일자별·검토용 패키지의
       결과 문서를 다시 만든다. 기본은 **별도 폴더**(40_산출물/재현_YYYY-MM-DD/)에 쓰고, `--diff` 로 원 문서와
       대조한다(생성 시각 줄은 무시). `--in-place` 는 원래 경로에 덮어쓰고 마지막에 정정 배너를 다시 붙인다.

단계
    data   외부데이터 변환·키매칭 — 패널을 다시 만든다. 기본 건너뜀(`--with-data`). 항상 원래 경로에 쓴다.
    light  패널을 읽기만 하는 분석 (각 수 초~수십 초)
    heavy  Phase 3 사다리 6종, 일반화 2종, Phase 4 (각 수 분; `--heavy` 로 포함)
    post   정정 배너 재적용 (`--in-place` 일 때만)

    python 30_분석/run_all.py --list
    python 30_분석/run_all.py                     # light 만, 재현 폴더에
    python 30_분석/run_all.py --heavy --diff      # 전부 돌리고 원 문서와 대조
    python 30_분석/run_all.py --only 검정력_명세 결과민감_구분
    python 30_분석/run_all.py --from Phase3_event --heavy
"""
from __future__ import annotations

import argparse
import difflib
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = "20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026"
P = "30_분석/출력/panel_judge_round.csv"
EXT = "30_분석/외부데이터/scrape_ufc_stats"
RDA = "30_분석/외부데이터/ufc_stats_scrape.rda"
PKG = "40_산출물/검토용_2026-10"

# (이름, 단계, 명령, 기대 산출물[canonical 경로]). 경로는 모두 볼트 루트 기준.
STEPS = [
    ("외부데이터_변환", "data", f"30_분석/외부데이터_변환.py --src {EXT} --rda 20_원본보관/데이터원본/ufc_stats.rda --out 30_분석/외부데이터/ufc_stats_scrape --report 10_일자별/2026-10-02/외부데이터_변환.md",
     ["10_일자별/2026-10-02/외부데이터_변환.md", RDA]),
    ("키매칭", "data", f"30_분석/키매칭.py --mmad {D} --ufc {RDA} --out 30_분석/출력 --report 10_일자별/2026-10-02/키매칭_신패널.md",
     ["10_일자별/2026-10-02/키매칭_신패널.md", P]),
    ("표본_흐름표", "light", f"30_분석/표본_흐름표.py --data {D} --panel {P} --out {PKG}",
     [f"{PKG}/표본_흐름표.md", f"{PKG}/labels_L3_rounds.csv"]),
    ("검토_계산예시", "light", f"30_분석/검토_계산예시.py --data {D} --labels {PKG}/labels_L3_rounds.csv --out {PKG}/계산_예시.md",
     [f"{PKG}/계산_예시.md"]),
    ("갈림비율_기간", "light", f"30_분석/갈림비율_기간.py --data {D} --report 10_일자별/2026-10-13/갈림비율_기간.md",
     ["10_일자별/2026-10-13/갈림비율_기간.md"]),
    ("난이도_3분위", "light", f"30_분석/난이도_3분위.py --data {D} --panel {P} --report 10_일자별/2026-10-02/난이도_3분위.md",
     ["10_일자별/2026-10-02/난이도_3분위.md"]),
    ("재검토_수치", "light", f"30_분석/재검토_2026-09-16.py --data {D} --panel {P} --report 10_일자별/2026-10-02/재검토_수치_신패널.md",
     ["10_일자별/2026-10-02/재검토_수치_신패널.md"]),
    ("재검토2_수치", "light", f"30_분석/재검토2_2026-09-29.py --data {D} --panel {P} --ext {EXT} --rda 20_원본보관/데이터원본/ufc_stats.rda --report 10_일자별/2026-10-02/재검토2_수치_신패널.md",
     ["10_일자별/2026-10-02/재검토2_수치_신패널.md"]),
    ("컨트롤타임_진단", "light", f"30_분석/컨트롤타임_예비진단.py --ext {EXT} --panel {P} --report 10_일자별/2026-10-02/컨트롤타임_진단_신패널.md",
     ["10_일자별/2026-10-02/컨트롤타임_진단_신패널.md"]),
    ("경기내_재현성", "light", f"30_분석/경기내_재현성.py --data {D} --report 10_일자별/2026-09-09/경기내_재현성.md --figdir 10_일자별/2026-09-09/figures",
     ["10_일자별/2026-09-09/경기내_재현성.md"]),
    ("검정력_명세", "light", f"30_분석/검정력_명세.py --data {D} --out 10_일자별/2026-10-30/검정력_명세.md",
     ["10_일자별/2026-10-30/검정력_명세.md"]),
    ("결과민감_구분", "light", f"30_분석/결과민감_구분.py --data {D} --out 10_일자별/2026-10-30/결과민감_구분.md",
     ["10_일자별/2026-10-30/결과민감_구분.md"]),
    ("심판쌍_일치율", "light", f"30_분석/심판쌍_일치율.py --data {D} --report 10_일자별/2026-10-21/심판쌍_일치율.md",
     ["10_일자별/2026-10-21/심판쌍_일치율.md"]),
    ("팬_vs_만장일치", "light", f"30_분석/팬_vs_만장일치.py --data {D} --report 10_일자별/2026-10-13/팬_vs_만장일치.md",
     ["10_일자별/2026-10-13/팬_vs_만장일치.md", "30_분석/출력/외부판정_경기.csv"]),
    ("패널_부분식별", "light", f"30_분석/패널_부분식별.py --data {D} --report 10_일자별/2026-10-18/패널_부분식별.md",
     ["10_일자별/2026-10-18/패널_부분식별.md"]),
    ("Phase3_event", "heavy", f"30_분석/Phase3_사다리.py --data {D} --panel {P} --scheme event --out 10_일자별/2026-10-06",
     ["10_일자별/2026-10-06/Phase3_결과표_event.md", "30_분석/출력/phase3_oof_event.csv"]),
    ("Phase3_fight", "heavy", f"30_분석/Phase3_사다리.py --data {D} --panel {P} --scheme fight --out 10_일자별/2026-10-06",
     ["10_일자별/2026-10-06/Phase3_결과표_fight.md"]),
    ("Phase3_y_fan", "heavy", f"30_분석/Phase3_사다리.py --data {D} --panel {P} --scheme event --target y_fan --out 10_일자별/2026-10-13",
     ["10_일자별/2026-10-13/Phase3_결과표_event_y_fan.md"]),
    ("Phase3_since2019", "heavy", f"30_분석/Phase3_사다리.py --data {D} --panel {P} --scheme event --since 2019 --out 10_일자별/2026-10-13",
     ["10_일자별/2026-10-13/Phase3_결과표_event_since2019.md"]),
    ("Phase3_y_ext", "heavy", f"30_분석/Phase3_사다리.py --data {D} --panel {P} --scheme event --target y_ext --out 10_일자별/2026-10-13",
     ["10_일자별/2026-10-13/Phase3_결과표_event_y_ext.md"]),
    ("Phase3_gam", "heavy", f"30_분석/Phase3_사다리.py --data {D} --panel {P} --scheme event --with-gam --out 10_일자별/2026-10-21",
     ["10_일자별/2026-10-21/Phase3_결과표_event_gam.md"]),
    ("외부반대_진단", "heavy", f"30_분석/외부반대_진단.py --oof 30_분석/출력/phase3_oof_event.csv --flags 30_분석/출력/외부판정_경기.csv --panel {P} --report 10_일자별/2026-10-13/외부반대_진단.md",
     ["10_일자별/2026-10-13/외부반대_진단.md"]),
    ("일반화_심판간", "heavy", f"30_분석/일반화_심판간.py --data {D} --panel {P} --oof 30_분석/출력/phase3_oof_event.csv --report 10_일자별/2026-10-21/일반화_심판간.md",
     ["10_일자별/2026-10-21/일반화_심판간.md"]),
    ("일반화_시기", "heavy", f"30_분석/일반화_시기.py --data {D} --panel {P} --report 10_일자별/2026-10-21/일반화_시기.md",
     ["10_일자별/2026-10-21/일반화_시기.md"]),
    ("Phase4_부분식별", "heavy", f"30_분석/Phase4_부분식별.py --data {D} --panel {P} --report 10_일자별/2026-10-21/Phase4_부분식별.md",
     ["10_일자별/2026-10-21/Phase4_부분식별.md"]),
    ("패널_의존시나리오", "light", f"30_분석/패널_의존시나리오.py --data {D} --report 10_일자별/2026-11-29/패널_의존시나리오.md",
     ["10_일자별/2026-11-29/패널_의존시나리오.md"]),
    ("홀드아웃_검산2023", "heavy", f"30_분석/Phase3_홀드아웃.py --data {D} --panel {P} --rehearsal 2023 --report 10_일자별/2026-11-29/Phase3_홀드아웃_검산2023.md",
     ["10_일자별/2026-11-29/Phase3_홀드아웃_검산2023.md"]),
    # 홀드아웃은 2026-11-29 에 한 번 열었다(§28-2). 여기서의 실행은 같은 코드의 재현 확인이며 개봉 기록에 '재실행'으로 남는다.
    ("Phase3_홀드아웃", "heavy", f"30_분석/Phase3_홀드아웃.py --data {D} --panel {P} --confirm-open --report 10_일자별/2026-11-29/Phase3_홀드아웃.md",
     ["10_일자별/2026-11-29/Phase3_홀드아웃.md", "30_분석/출력/phase3_holdout_pred.csv"]),
    # 2026-12-07 (§29) — 지도교수 3차 피드백 반영
    ("자료사용_이력", "light", f"30_분석/자료사용_이력.py --data {D} --report 10_일자별/2026-12-07/자료사용_이력.md",
     ["10_일자별/2026-12-07/자료사용_이력.md"]),
    ("부분식별_보완", "light", f"30_분석/부분식별_보완.py --data {D} --report 10_일자별/2026-12-07/부분식별_보완.md",
     ["10_일자별/2026-12-07/부분식별_보완.md"]),
    ("동기사례", "light", f"30_분석/동기사례.py --data {D} --fight 6740 --report 10_일자별/2026-11-29/동기사례_6740.md",
     ["10_일자별/2026-11-29/동기사례_6740.md"]),
    ("홀드아웃_다중성(추가 탐색)", "light", "30_분석/홀드아웃_다중성.py --report 10_일자별/2026-11-29/홀드아웃_다중성.md",
     ["10_일자별/2026-11-29/홀드아웃_다중성.md"]),
    ("추가검증_표본가늠(추가 탐색)", "light", "30_분석/추가검증_표본가늠.py --report 10_일자별/2026-11-29/추가검증_표본가늠.md",
     ["10_일자별/2026-11-29/추가검증_표본가늠.md"]),
    ("최종평가", "heavy", f"30_분석/최종평가.py --data {D} --panel {P} --report 10_일자별/2026-12-07/최종평가.md",
     ["10_일자별/2026-12-07/최종평가.md"]),
    ("정정_배너", "post", "30_분석/정정_배너.py --reapply", []),
]
OUT_PREFIXES = ("10_일자별/", f"{PKG}/", PKG)
STAMP = re.compile(r"(생성[:：].*\d{4}-\d{2}-\d{2}|\d{4}-\d{2}-\d{2} \d{2}:\d{2})")


def remap(s: str, root: Path | None) -> str:
    """결과 문서 경로만 재현 폴더로 돌린다. 입력(원본·패널·출력 csv)은 그대로."""
    if root is None:
        return s
    toks = []
    for t in s.split(" "):
        if t.startswith("10_일자별/") or t.startswith(PKG):
            t = f"{root}/{t}"
        toks.append(t)
    return " ".join(toks)


def diff_md(new: Path, old: Path) -> tuple[int, int]:
    """생성 시각 줄을 뺀 뒤 다른 줄 수를 센다. (다른 줄 수, 전체 줄 수)"""
    def clean(p):
        return [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip() and not STAMP.search(l) and "정정배너" not in l and "최초 개봉" not in l and "재실행" not in l and not l.startswith(">")]
    a, b = clean(old), clean(new)
    changed = sum(1 for l in difflib.unified_diff(a, b, lineterm="", n=0) if l.startswith(("+", "-")) and not l.startswith(("+++", "---")))
    return changed, max(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--in-place", action="store_true", help="원래 경로에 덮어쓰고 정정 배너 재적용")
    ap.add_argument("--out-root", type=str, default=None, help="재현 폴더 (기본 40_산출물/재현_YYYY-MM-DD)")
    ap.add_argument("--with-data", action="store_true", help="변환·키매칭부터 (패널을 다시 만든다, 항상 원래 경로)")
    ap.add_argument("--heavy", action="store_true", help="Phase 3·일반화·Phase 4 포함")
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--from", dest="from_", default=None)
    ap.add_argument("--diff", action="store_true", help="재현 결과를 원 문서와 대조 (재현 폴더 모드에서만)")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    if a.list:
        for n, st, cmd, outs in STEPS:
            print(f"{st:5s} {n:18s} {cmd.split(' ')[0]}  →  {', '.join(outs) if outs else '(제자리)'}")
        return
    root = None if a.in_place else Path(a.out_root or f"40_산출물/재현_{datetime.now():%Y-%m-%d}")
    sel = []
    started = a.from_ is None
    for n, st, cmd, outs in STEPS:
        if n == a.from_:
            started = True
        if a.only and n not in a.only:
            continue
        if not a.only and not started:
            continue
        if st == "data" and not a.with_data and not a.only:
            continue
        if st == "heavy" and not a.heavy and not a.only:
            continue
        if st == "post" and not a.in_place:
            continue
        sel.append((n, st, cmd, outs))

    log = [f"# run_all 실행 기록 — {datetime.now():%Y-%m-%d %H:%M}", "",
           f"모드: {'원래 경로(in-place)' if root is None else f'재현 폴더 `{root}`'} · 파이썬 `{a.python}`", "",
           "| 단계 | 이름 | 상태 | 소요(s) | 산출물 확인 | 원 문서와 다른 줄 |", "|---|---|---|---:|---|---:|"]
    fails = 0
    for n, st, cmd, outs in sel:
        full = remap(cmd, root)
        argv = [a.python, "-X", "utf8", *shlex.split(full)]
        print(f"\n### [{st}] {n}\n    {' '.join(argv[3:])}", flush=True)
        if a.dry_run:
            continue
        t0 = time.time()
        r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        dt = time.time() - t0
        ok = r.returncode == 0
        mapped = [ROOT / remap(o, root) for o in outs]
        exist = all(p.exists() for p in mapped)
        dtxt = ""
        if a.diff and root is not None and ok:
            parts = []
            for o, m in zip(outs, mapped):
                if m.suffix == ".md" and (ROOT / o).exists() and m.exists():
                    c, tot = diff_md(m, ROOT / o)
                    parts.append(f"{Path(o).name} {c}/{tot}")
            dtxt = "; ".join(parts)
        status = "OK" if ok and exist else ("실패" if not ok else "산출물 없음")
        if status != "OK":
            fails += 1
            print(r.stdout[-1500:], r.stderr[-3000:], sep="\n", flush=True)
        else:
            print(f"    → {status}, {dt:.0f}s" + (f", diff {dtxt}" if dtxt else ""), flush=True)
        log.append(f"| {st} | {n} | {status} | {dt:.0f} | {'○' if exist else '×'} | {dtxt or '—'} |")
    if a.dry_run:
        return
    log += ["", "다른 줄 수는 생성 시각 줄과 정정 배너를 뺀 뒤 센 것. 0 이면 원 문서와 동일. heavy 단계의 부트스트랩·GBM 은 시드 고정이라 같은 환경이면 0 이어야 한다.",
            "", f"생성: `30_분석/run_all.py`, {datetime.now():%Y-%m-%d %H:%M}"]
    log_path = (ROOT / (root or Path("10_일자별") / f"{datetime.now():%Y-%m-%d}") / "run_all_실행기록.md")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():                      # 같은 폴더에 나눠 돌리면 이어 적는다
        log[0] = f"## 이어서 — {datetime.now():%Y-%m-%d %H:%M}"
        log_path.write_text(log_path.read_text(encoding="utf-8") + "\n\n" + "\n".join(log), encoding="utf-8")
    else:
        log_path.write_text("\n".join(log), encoding="utf-8")
    print(f"\n기록: {log_path.relative_to(ROOT)}  (실패 {fails})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
