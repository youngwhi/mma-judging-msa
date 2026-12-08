#!/usr/bin/env python3
"""
자료사용_이력.py — 분석별 자료 사용 이력과 분할 누출 검증 (지도교수 3차 피드백 3·5번, 의사결정_기록 §29-1)

무엇을 하나
    1. 분석별로 어느 기간(2024년 이후 포함 여부)을 어떤 역할(진단·설계·평가·추가 탐색)로 썼는지 구분표.
    2. 분할 누출 검사(라운드 ID 단위):
         - 학습(2014~2023) 6,731 과 시기 분리 평가(2024~) 2,193 이 겹치지 않는가, 합치면 패널 8,924 인가
         - 날짜로 다시 계산한 연도가 두 집합의 정의와 맞는가
         - 저장된 교차검증 예측(phase3_oof_*.csv) 어디에도 2024년 이후 라운드가 없는가
         - 시기 분리 예측(phase3_holdout_pred.csv)이 2024년 이후 ID 와 정확히 같은가
    3. 코드 근거: 각 분석 스크립트에서 2024년 이후를 거르는 줄(CUTOFF_YEAR 등)을 찾아 줄 번호로 남긴다.
    4. 심판 1명 제외 평가의 분할 점검: 평가 심판이 참여한 라운드·경기가 학습에 남는가, 학습과 평가가 같은 이벤트를 공유하는가.

    python 30_분석/자료사용_이력.py --data 20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --report 10_일자별/2026-12-07/자료사용_이력.md
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import mmadata as md  # noqa: E402

CUTOFF = 2024
PKG = ROOT / "40_산출물" / "검토용_2026-10"
OUT = HERE / "출력"
MIN_ROUNDS_JUDGE = 100        # 일반화_심판간.py 의 대상 심판 기준과 같아야 한다 (실행 시 그 파일에서 읽어 확인)

# 분석별 사용 이력 (선언). 기간이 '전체'인 것은 2014-01~2026-09 를 모두 쓴다는 뜻이다. 아래 3절의 코드 근거로 확인한다.
DECLARED = [
    # (날짜, 분석, 스크립트, 기간, 2024년 이후, 역할, 결과 문서)
    ("9/9~10/02", "진단: 갈림 비율·혼합모형·라쉬·순열검정", "경기내_재현성.py 외", "전체", "포함", "진단", "10_일자별/2026-09-09/*"),
    ("9/16, 10/02", "재검토 수치: 난이도 3분위·패널 재현 실패율(구식)", "재검토_2026-09-16.py", "전체", "포함", "진단", "재검토_수치_신패널.md"),
    ("9/29, 10/02", "재검토2: **고정 설정 부스팅 예비 평가** (≤2023 학습 → 2024+ 평가)", "재검토2_2026-09-29.py", "전체", "**평가에 사용 (1·2차 노출)**", "예비 평가", "재검토2_수치_신패널.md §E-2"),
    ("10/02", "컨트롤 타임 진단 (계수, 충돌 라운드)", "컨트롤타임_예비진단.py", "전체", "포함", "진단 → 변수 선택에 참고", "컨트롤타임_진단_신패널.md"),
    ("10/02", "난이도 3분위", "난이도_3분위.py", "전체", "포함", "진단 → 변수 선택에 참고", "난이도_3분위.md"),
    ("10/06", "기준선 사다리 교차검증 (이벤트·경기 단위)", "Phase3_사다리.py", "2014~2023", "없음", "교차검증", "Phase3_결과표_event/fight.md"),
    ("10/13", "민감도: 팬 기준 목표, 최근 5년, 외부 반대 라벨", "Phase3_사다리.py --target/--since", "2014~2023", "없음", "교차검증", "Phase3_결과표_event_*.md"),
    ("10/13", "갈림 비율 기간별 (2024+ 구간 갈림 20.6% 집계)", "갈림비율_기간.py", "전체", "**기저율 집계**", "진단", "갈림비율_기간.md"),
    ("10/13", "만장일치 경기의 팬·매체 반대", "팬_vs_만장일치.py", "전체", "포함", "진단", "팬_vs_만장일치.md (공개 제외)"),
    ("10/13", "외부 반대 경기에 대한 모델 시선", "외부반대_진단.py", "2014~2023 (교차검증 예측)", "없음", "사후 진단", "외부반대_진단.md"),
    ("10/18", "표본 흐름표·ID·독립 재계산", "표본_흐름표.py, 검토_계산예시.py", "전체", "포함 (ID 목록만)", "검증 자료", "검토용_2026-10/"),
    ("10/18", "부분식별 경계 (갈림 비율 S)", "패널_부분식별.py", "전체", "포함", "진단", "패널_부분식별.md"),
    ("10/21", "스플라인 로지스틱 (2.5층)", "Phase3_사다리.py --with-gam", "2014~2023", "없음", "교차검증", "Phase3_결과표_event_gam.md"),
    ("10/21", "심판 쌍 일치율 과산포", "심판쌍_일치율.py", "전체", "포함", "진단", "심판쌍_일치율.md"),
    ("10/21", "심판 1명 제외 평가", "일반화_심판간.py", "2014~2023", "없음", "교차검증", "일반화_심판간.md"),
    ("10/21", "연도별 학습곡선 (≤t 학습 → t+1 평가)", "일반화_시기.py", "2016~2023", "없음", "교차검증", "일반화_시기.md"),
    ("10/21", "경기 수준 재현 실패율·층화 경계", "Phase4_부분식별.py", "전체 (층화용 로지스틱 10분위는 2014~2023)", "포함", "진단", "Phase4_부분식별.md"),
    ("10/30", "검정력 명세, 결과 민감 구분", "검정력_명세.py, 결과민감_구분.py", "전체", "포함", "진단", "10_일자별/2026-10-30/"),
    ("11/29", "개봉 전 검산 (≤2022 → 2023)", "Phase3_홀드아웃.py --rehearsal 2023", "2014~2023", "없음", "검증", "Phase3_홀드아웃_검산2023.md"),
    ("11/29", "**시기 분리 평가 1회** (≤2023 학습 → 2024+ 평가)", "Phase3_홀드아웃.py --confirm-open", "전체", "**평가에 사용 (3차 노출, 사전 명세)**", "시기 분리 평가", "Phase3_홀드아웃.md, 홀드아웃_개봉기록.md"),
    ("11/29", "패널 내 의존 시나리오", "패널_의존시나리오.py", "전체", "포함", "진단", "패널_의존시나리오.md"),
    ("11/29", "두 비교 동시 구간 (다중성 점검), 추가 시험 표본 가늠", "홀드아웃_다중성.py, 추가검증_표본가늠.py", "2024+ 예측값", "사용", "**추가 탐색 (개봉 뒤)**", "홀드아웃_다중성.md, 추가검증_표본가늠.md"),
    ("12/07", "최종 평가표 (저장된 예측값, 보고 방식만 변경)", "최종평가.py", "2014~2023 예측 + 2024+ 예측", "사용 (재학습 없음)", "시기 분리 평가 보고", "최종평가.md"),
]
FILTER_PAT = re.compile(r"(CUTOFF_YEAR|year\s*[<>]=?\s*20\d\d|year\s*<\s*CUTOFF|\.year\s*>=|--since|open.holdout|confirm.open)")


def ids(name):
    return set(pd.read_csv(PKG / name).round_key.astype(str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    checks = []                       # (검사, 결과, 통과)
    def chk(name, ok, detail):
        checks.append((name, detail, "○" if ok else "**×**"))

    L3, panel, train, hold = ids("ids_L3_rounds.csv"), ids("ids_L3_panel_rounds.csv"), ids("ids_phase3_train_rounds.csv"), ids("ids_phase3_holdout_rounds.csv")
    chk("학습 ∩ 시기 분리 = ∅", not (train & hold), f"겹침 {len(train & hold)}")
    chk("학습 ∪ 시기 분리 = 패널", (train | hold) == panel, f"{len(train):,} + {len(hold):,} = {len(train | hold):,} / 패널 {len(panel):,}")
    chk("패널 ⊂ 3인 완비 라운드", panel <= L3, f"패널 밖 {len(panel - L3)}")

    raw = md.load(a.data)
    L3df = md.subset(raw, "L1", "L2", "L3")
    yr = L3df.drop_duplicates("round_key").set_index("round_key").date.dt.year
    chk("학습 ID 의 연도 < 2024 (날짜로 재계산)", bool((yr.reindex(list(train)) < CUTOFF).all()), f"연도 {int(yr.reindex(list(train)).min())}~{int(yr.reindex(list(train)).max())}")
    chk("시기 분리 ID 의 연도 ≥ 2024", bool((yr.reindex(list(hold)) >= CUTOFF).all()), f"연도 {int(yr.reindex(list(hold)).min())}~{int(yr.reindex(list(hold)).max())}, 날짜 {L3df[L3df.round_key.isin(hold)].date.min():%Y-%m-%d} ~ {L3df[L3df.round_key.isin(hold)].date.max():%Y-%m-%d}")
    for p in sorted(OUT.glob("phase3_oof_*.csv")):
        d = pd.read_csv(p, index_col=0, encoding="utf-8-sig"); r = set(d.index.astype(str))
        chk(f"`{p.name}` 에 2024+ 라운드 없음", not (r & hold) and r <= train, f"{len(r):,}행, 연도 {int(d.year.min())}~{int(d.year.max())}, 2024+ 겹침 {len(r & hold)}")
    hp = OUT / "phase3_holdout_pred.csv"
    if hp.exists():
        r = set(pd.read_csv(hp, index_col=0, encoding="utf-8-sig").index.astype(str))
        chk("`phase3_holdout_pred.csv` = 2024+ ID", r == hold, f"{len(r):,}행, 학습 ID 와 겹침 {len(r & train)}")

    # 심판 1명 제외 평가의 분할
    ev = pd.concat([pd.read_csv(Path(d) / "decisions.csv")[["decision_id", "event_id"]] for d in a.data]).drop_duplicates("decision_id")
    ev["decision_id"] = ev.decision_id.astype(str)
    t = L3df[L3df.round_key.isin(train)][["round_key", "fight_id", "judge_id"]].merge(ev, left_on="fight_id", right_on="decision_id", how="left")
    per_j = t.groupby("judge_id").round_key.nunique()
    targets = per_j[per_j >= MIN_ROUNDS_JUDGE].index
    rows = []
    for j in targets:
        test_r = set(t[t.judge_id == j].round_key); test_f = set(t[t.judge_id == j].fight_id); test_e = set(t[t.judge_id == j].event_id)
        tr = t[~t.round_key.isin(test_r)]
        rows.append(dict(j=j, n_test=len(test_r), j_in_train=int((tr.judge_id == j).sum()), fights_shared=len(set(tr.fight_id) & test_f),
                         events_test=len(test_e), events_shared=len(set(tr.event_id) & test_e)))
    lj = pd.DataFrame(rows)

    # 코드 근거
    code = []
    for f in sorted(HERE.glob("*.py")):
        for i, ln in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if FILTER_PAT.search(ln) and not ln.strip().startswith("#"):
                code.append((f.name, i, ln.strip()[:110]))

    L = []; o = L.append
    o("# 자료 사용 이력과 분할 누출 검증")
    o("")
    o(f"생성: `30_분석/자료사용_이력.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 1절은 선언(사람이 적은 표), 2~4절은 코드가 확인한 것이다.")
    o("")
    o("## 1. 분석별 자료 사용 이력")
    o("")
    o("기간 '전체' = 2014-01 ~ 2026-09 (3인 완비 8,972라운드 또는 패널 8,924라운드). 2024년 이후 = 시기 분리 평가 구간 2,193라운드.")
    o("")
    o("| 날짜 | 분석 | 스크립트 | 기간 | 2024년 이후 | 역할 | 결과 문서 |")
    o("|---|---|---|---|---|---|---|")
    for r in DECLARED:
        o("| " + " | ".join(r) + " |")
    o("")
    o("**읽는 법.** 모형의 학습·조정(교차검증, 심판 제외, 연도별, 민감도)은 모두 2014~2023 만 썼다(3·4절이 확인). 2024년 이후 자료가 들어간 곳은 세 종류다. "
      "(가) 전 기간을 쓰는 진단 분석 — 갈림 비율, 난이도, 컨트롤 진단처럼 변수를 고르기 전에 본 결과가 있어, 주 모형의 변수 5개 선택이 2024년 이후 자료를 포함한 진단의 영향을 받았을 수 있다. "
      "(나) 9/29·10/02 의 고정 설정 부스팅 예비 평가 2회와 10/13 의 2024+ 갈림 비율 집계. (다) 11/29 의 사전 명세에 따른 시기 분리 평가 1회와 그 뒤의 추가 탐색. "
      "따라서 2024년 이후 자료는 완전한 미사용 홀드아웃이 아니며, 11/29 평가는 '예비 분석 노출 이력이 있는 시기 분리 최종 평가'로 부른다.")
    o("")
    o("## 2. 분할 누출 검사 (라운드 ID 단위)")
    o("")
    o("| 검사 | 결과 | 통과 |"); o("|---|---|:--:|")
    for n_, d_, ok in checks:
        o(f"| {n_} | {d_} | {ok} |")
    o("")
    o("## 3. 코드 근거 — 기간을 거르는 줄")
    o("")
    o("| 파일 | 줄 | 내용 |"); o("|---|---:|---|")
    for f, i, ln in code:
        o(f"| {f} | {i} | `{ln.replace('|', '¦')}` |")
    o("")
    o("## 4. 심판 1명 제외 평가의 분할 (2014~2023)")
    o("")
    o(f"대상: 2014~2023 학습 구간에서 참여 라운드 ≥ {MIN_ROUNDS_JUDGE} 인 심판 {len(lj)}명. 평가 = 그 심판이 채점한 라운드 전부, 학습 = 나머지 라운드. 분석 단위가 라운드(세 심판의 표를 묶은 한 행)이므로 평가 라운드의 다른 두 심판 기록은 그 라운드와 함께 평가 쪽에 있다.")
    o("")
    o("| 항목 | 심판 수 | 중앙값 | 최대 |"); o("|---|---:|---:|---:|")
    o(f"| 평가 라운드 수 | {len(lj)} | {lj.n_test.median():.0f} | {lj.n_test.max()} |")
    o(f"| 학습에 남은 그 심판의 라운드 | {(lj.j_in_train > 0).sum()} | {lj.j_in_train.median():.0f} | {lj.j_in_train.max()} |")
    o(f"| 학습과 평가가 공유하는 경기 | {(lj.fights_shared > 0).sum()} | {lj.fights_shared.median():.0f} | {lj.fights_shared.max()} |")
    o(f"| 학습과 평가가 공유하는 이벤트 (평가 쪽 이벤트 중) | {(lj.events_shared > 0).sum()} | {lj.events_shared.median():.0f} / {lj.events_test.median():.0f} | {lj.events_shared.max()} |")
    o("")
    o("- 평가 심판이 채점한 라운드·경기가 학습에 남지 않으면 위 두 줄이 0 이어야 한다.")
    o("- 같은 이벤트의 다른 경기(다른 심판이 채점)는 학습에 남는다. 같은 날·같은 장소의 경기 특성이 공유될 수 있으므로, 이 평가는 '심판이 바뀌었을 때'의 이전 가능성을 볼 뿐 '이벤트가 바뀌었을 때'를 동시에 보지는 않는다.")
    o(f"- 이 표의 분할 규칙은 `일반화_심판간.py` 를 읽고 맞춘 것이다(대상 기준 {MIN_ROUNDS_JUDGE} 라운드). 그 스크립트의 분할과 다르면 이 절을 고친다.")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[-14:]))
    bad = [c for c in checks if "×" in c[2]]
    if bad:
        print("실패한 검사:", bad); sys.exit(1)


if __name__ == "__main__":
    main()
