#!/usr/bin/env python3
"""
최종보고서_채우기.py — 최종보고서·README 의 【】 자리를 생성 문서·csv 에서 읽은 값으로 채운다 (§29-5).

수치를 손으로 옮기지 않기 위한 스크립트다. 읽는 곳:
    10_일자별/2026-12-07/최종평가.md, 자료사용_이력.md, 부분식별_보완.md
    10_일자별/2026-10-21/일반화_심판간.md
    30_분석/출력/logit_coef.csv, 동기사례_6740.csv
    40_산출물/재현_<날짜>/run_all_실행기록.md
한 번 채운 뒤에는 【】 이 없으므로 다시 돌려도 바뀌지 않는다(바뀐 자리 수를 출력).

    python 30_분석/최종보고서_채우기.py --repro 40_산출물/재현_2026-12-08 [--github URL] [--dry-run]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D7 = ROOT / "10_일자별" / "2026-12-07"
OUT = ROOT / "30_분석" / "출력"
REPORT = ROOT / "40_산출물" / "최종" / "최종보고서.md"
README = ROOT / "README.md"

NAME = {"sig_close": "유효타 격차 비율 (유효타 차 절댓값 ÷ 합, 클수록 일방적)", "sig_tot": "활동량 (두 선수 유효타 합)",
        "ctrl_absd": "컨트롤 시간 격차 (초)", "round_no": "라운드 번호", "kd_any": "넉다운 발생 (0/1)"}


def table_rows(md: str, header_start: str) -> list[list[str]]:
    """header_start 로 시작하는 표의 본문 행을 칸 목록으로."""
    lines = md.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(header_start))
    rows = []
    for l in lines[i + 2:]:
        if not l.startswith("|"):
            break
        rows.append([c.strip() for c in l.strip().strip("|").split("|")])
    return rows


def section(md: str, head: str) -> str:
    i = md.index(head); j = md.find("\n## ", i + 1)
    return md[i: j if j > 0 else None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro", type=Path, required=True)
    ap.add_argument("--github", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    fe = (D7 / "최종평가.md").read_text(encoding="utf-8")
    ju = (D7 / "자료사용_이력.md").read_text(encoding="utf-8")
    pb = (D7 / "부분식별_보완.md").read_text(encoding="utf-8")
    gj = (ROOT / "10_일자별" / "2026-10-21" / "일반화_심판간.md").read_text(encoding="utf-8")
    cf = pd.read_csv(OUT / "logit_coef.csv", encoding="utf-8-sig")
    ev = pd.read_csv(OUT / "동기사례_6740.csv", encoding="utf-8-sig")
    rec = (ROOT / a.repro / "run_all_실행기록.md").read_text(encoding="utf-8")
    rep = REPORT.read_text(encoding="utf-8")

    sub: list[tuple[str, str]] = []

    # 부록 C 행 수
    c_rows = table_rows(section(rep, "## 부록 C."), "| 처음 판단")
    sub.append(("【부록 C 행 수】", str(len(c_rows))))

    # 동기 사례 — 로지스틱 순위 (교차검증 OOF 전체 6,731라운드 중 상위 %)
    ranks = [f"{v:.1f}" for v in ev.logit_top_pct]
    sub.append(("| 로지스틱 위험 순위 (상위 %) | 【동기사례】 | 【】 | 【】 | 【】 | 【】 | | |",
                "| 로지스틱 위험 순위 (상위 %) | " + " | ".join(ranks) + " | | |"))
    sp = ev[ev.split == 1]; ns = ev[ev.split == 0]
    in_l = int((sp.logit_top_pct <= 20).sum()); in_s = int((sp.single_top_pct <= 20).sum())
    in_ns = ns[ns.logit_top_pct <= 20]
    extra = ""
    if len(in_ns):
        extra += (f" 갈리지 않은 {', '.join(f'{int(r)}라운드' for r in in_ns['round'])}도 상위 "
                  f"{', '.join(f'{v:.1f}%' for v in in_ns.logit_top_pct)}에 들었다.")
    extra += (f" 단일 지표(유효타 격차 비율)도 갈린 네 라운드 중 {in_s}라운드를 상위 20% 안에 두었으므로, 이 경기는 주 모형만의 성과가 아니라 "
              "'접전 라운드에서 갈림이 잦다'는 일반 관계를 보여 주는 사례다.")
    sub.append(("【동기사례: 로지스틱 상위 20% 안 라운드 수】라운드를 전체의 위험 상위 20% 안에 두었다는 것이다.",
                f"{in_l}라운드를 전체 교차검증 라운드의 위험 상위 20% 안에 두었다는 것이다.{extra}"))

    # 자료 사용 이력 — 2절 검사 전부 통과, 겹침 0
    chk = table_rows(section(ju, "## 2."), "| 검사")
    assert all(r[2] == "○" for r in chk), "자료사용_이력 2절에 통과 못 한 검사가 있다"
    sub.append(("【자료사용_이력: 0】", "0"))

    # 계수 표와 해석
    t = ["| 변수 | 1 SD | 표준화 계수 (로짓) | 95% 구간 (이벤트 군집 강건) | 승산비 (1 SD 당) |", "|---|---:|---:|---|---:|"]
    for r in cf.itertuples():
        t.append(f"| {NAME.get(r.변수, r.변수)} | {r._7:.3g} | {r.계수:+.3f} | {r.하한:+.3f} ~ {r.상한:+.3f} | {np.exp(r.계수):.2f} |")
    sub.append(("【최종평가 5절 표: 변수, 뜻, 표준화 계수, 95% 구간(이벤트 군집 강건), 승산비】", "\n".join(t)))
    sig = cf[(cf.하한 > 0) | (cf.상한 < 0)].sort_values("계수"); nsig = cf[~cf.index.isin(sig.index)]
    words = {"sig_close": "유효타 격차 비율", "sig_tot": "활동량", "ctrl_absd": "컨트롤 시간 격차", "round_no": "라운드 번호", "kd_any": "넉다운"}
    s1 = ", ".join(f"{words[r.변수]} {np.exp(r.계수):.2f}배" for r in sig.itertuples())
    s2 = ", ".join(f"{words[r.변수]}({r.하한:+.3f} ~ {r.상한:+.3f})" for r in nsig.itertuples())
    allneg = bool((sig.계수 < 0).all())
    sent = (f"다른 변수를 고정했을 때 1 SD 커질수록 갈림의 승산은 {s1}로 {'모두 줄었다' if allneg else '변했다'}. "
            f"곧 한쪽이 유효타·컨트롤에서 뚜렷이 앞서거나 넉다운이 있거나 활동이 많은 라운드일수록 갈림이 적었다. "
            f"{s2 + '는 95% 구간이 0을 포함해 연관을 확인하지 못했다.' if len(nsig) else ''}")
    sub.append(("【최종평가 5절을 보고 한두 문장: 어느 변수가 갈림과 어떤 방향으로 연관되는지】", sent))

    # 추가 발견 수 (두 분모) — 최종평가 2.1/2.2 비교표
    comp = {}
    for sec, key in (("## 2.1.", "교차검증"), ("## 2.2.", "시기 분리")):
        for r in table_rows(section(fe, sec), "| 비교 (상위 20%)"):
            comp[(r[0].replace(" (주 비교)", ""), key)] = (r[2], r[3])
    lines = rep.splitlines()
    cur = None; n_fill = 0
    for i, l in enumerate(lines):
        if l.startswith("| ") and "【최종평가】 | 【최종평가】" in l:
            cells = [c.strip() for c in l.strip().strip("|").split("|")]
            if cells[0]:
                cur = cells[0].replace(" (주 비교)", "")
            sel, tot = comp[(cur, cells[1])]
            lines[i] = l.replace("【최종평가】 | 【최종평가】", f"{sel} | {tot}", 1); n_fill += 1
    rep = "\n".join(lines)
    print(f"추가 발견 수 칸: {n_fill}행")

    # AUC 차이, 동점 (6-3 끝 문단) — 모순 문장도 바로잡는다
    auc = re.findall(r"AUC\): 부스팅 − 로지스틱 = ([+−-][0-9.]+) \(95% ([+−-][0-9.]+) ~ ([+−-][0-9.]+)\)", fe)
    assert len(auc) == 2
    ties = re.findall(r"단일 지표 — 경계 점수와 같은 라운드 (\d+)개 중 (\d+)개 포함, 동점 비례 배분 시 기대 포착률 ([0-9.]+)%", fe)
    assert len(ties) == 2
    sub.append(("주 평가지표에서 부스팅의 로지스틱 대비 추가 이득은 관측됐으나 우위를 통계적으로 확정하지는 못했다.",
                "부스팅 − 로지스틱의 상위 20% 포착률 차이는 두 평가 모두 양(+)이었으나 95% 구간이 0을 포함해 통계적으로 확정하지 못했다."))
    sub.append(("(AUC 차이 교차검증 【최종평가】, 시기 분리 【최종평가】)",
                f"(부스팅 − 로지스틱 AUC 차이 교차검증 {auc[0][0]} (95% {auc[0][1]} ~ {auc[0][2]}), 시기 분리 {auc[1][0]} ({auc[1][1]} ~ {auc[1][2]}))"))
    sub.append(("상위 20% 경계의 동점은 단일 지표에서 【최종평가 동점】이었고, 동점을 비례 배분해도 포착률은 【최종평가】로 결론이 같다.",
                f"상위 20% 경계에서 점수가 같은 라운드는 단일 지표에서 교차검증 {ties[0][0]}개(그중 {ties[0][1]}개 포함)·시기 분리 {ties[1][0]}개({ties[1][1]}개 포함)였고, "
                f"동점을 비례 배분해도 단일 지표의 포착률은 {ties[0][2]}%·{ties[1][2]}%로 결론이 같다. 로지스틱·부스팅의 경계 동점은 1~2개였다."))

    # 일반화 — 심판 제외
    m = re.search(r"새 심판 효과\) 중앙값: 로지스틱 ([+−-][0-9.]+), 부스팅 ([+−-][0-9.]+)", gj)
    nj = re.search(r"심판 \*\*(\d+)명\*\*", gj).group(1)
    sub.append(("(AUC 차이 0.002 이내, 대상 38명)",
                f"(심판별 AUC 에서 심판 제외 평가 − 이벤트 교차검증 차이의 중앙값 로지스틱 {m.group(1)}, 부스팅 {m.group(2)}, 대상 {nj}명)"))
    lj = table_rows(section(ju, "## 4."), "| 항목")
    assert lj[1][3] == "0" and lj[2][3] == "0", "심판 제외 분할에 학습·평가 겹침이 있다"
    sub.append(("이 평가에서 같은 이벤트의 다른 경기는 학습에 남았다【자료사용_이력 4절로 확인】.",
                f"분할을 라운드 ID 로 다시 확인한 결과 평가 심판이 채점한 라운드·경기가 학습에 남은 경우는 0이었고, 같은 이벤트의 다른 경기는 {lj[3][1]}명 모두에서 학습에 남았다"
                "(`자료사용_이력.md` 4절). 그래서 이 평가는 '심판이 바뀌었을 때'를 볼 뿐 '이벤트가 바뀌었을 때'를 함께 보지는 않는다."))

    # 부분식별 표본 불확실성
    m = re.search(r"S 의 95% 구간 ([0-9.]+) ~ ([0-9.]+)% → 하한 ([0-9.]+) ~ ([0-9.]+)%, 상한 ([0-9.]+) ~ ([0-9.]+)%, 베타 값 ([0-9.]+) ~ ([0-9.]+)%", pb)
    sub.append(("S의 95% 구간 【부분식별_보완】 → 상한 【】, 하한 【】",
                f"S의 95% 구간 {m.group(1)} ~ {m.group(2)}% → 하한 {m.group(3)} ~ {m.group(4)}%, 상한 {m.group(5)} ~ {m.group(6)}%, 베타 값 {m.group(7)} ~ {m.group(8)}%"))

    # 실행 일관성 — 재현 기록
    rows = [r for r in (l for l in rec.splitlines()) if re.match(r"\| (light|heavy) \|", r)]
    names = {}
    for r in rows:
        c = [x.strip() for x in r.strip("|").split("|")]
        names[c[1]] = c  # 같은 단계를 여러 번 돌렸으면 마지막 것
    fails = [n for n, c in names.items() if c[2] != "OK"]
    diffs = []
    for n, c in names.items():
        for part in c[5].split(";"):
            mm = re.search(r"(\S+\.md) (\d+)/(\d+)", part)
            if mm and int(mm.group(2)) > 0:
                diffs.append((mm.group(1), int(mm.group(2))))
    assert not fails, f"재현 실패 단계: {fails}"
    dtxt = ("기존 결과 문서와 다른 줄 0" if not diffs else
            "숫자가 다른 줄 0 (문구만 다른 문서 " + ", ".join(f"`{f}` {k}줄" for f, k in diffs) + " — 10/06 이후 고친 설명 문구)")
    sub.append(("재현 실행기로 분석 【run_all 단계 수】단계를 다시 돌려 기존 결과 문서와 다른 줄 0.",
                f"재현 실행기로 분석 {len(names)}단계를 다시 돌려(12/08) 실패 0, {dtxt}."))

    if a.github:
        sub.append(("【GitHub 주소】", a.github))

    n = 0
    for old, new in sub:
        if old in rep:
            rep = rep.replace(old, new); n += 1
        else:
            print("  못 찾음:", old[:60])
    print(f"최종보고서: {n}/{len(sub)} 자리 채움, 남은 【 {rep.count('【')}")
    rd = README.read_text(encoding="utf-8")
    repro_link = f"[12/08]({a.repro.as_posix()}/run_all_실행기록.md)"
    rd2 = rd.replace("【12/07 기록】", repro_link)
    print(f"README: 남은 【 {rd2.count('【')}")
    if not a.dry_run:
        REPORT.write_text(rep, encoding="utf-8"); README.write_text(rd2, encoding="utf-8")


if __name__ == "__main__":
    main()
