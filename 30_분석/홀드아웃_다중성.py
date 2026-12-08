#!/usr/bin/env python3
"""
홀드아웃_다중성.py — 개봉 뒤(사후) 점검: 본 모델을 부스팅으로 바꿔 말해도 되는가

왜: 개봉 전에 본 모델을 로지스틱으로 정했고(§28-1), 홀드아웃에서 로지스틱은 단일 지표 대비 이득이 확인되지 않았으며
    부스팅은 확인됐다. '둘 중 통과한 쪽을 최종 모델로' 하면 검정을 두 번 한 셈이므로, 두 비교를 한꺼번에 봤을 때도
    부스팅의 이득이 남는지 본다(본페로니: 두 비교 각각 97.5% 구간). **사전 고정 분석이 아니다.** 모형을 다시 맞추지 않고
    저장된 홀드아웃 예측값만 쓴다.

    python 30_분석/홀드아웃_다중성.py --report 10_일자별/2026-11-29/홀드아웃_다중성.md
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from Phase3_사다리 import B_BOOT, BUDGETS, SEED, capture  # noqa: E402

LAYERS = ["1 단일 지표", "2 로지스틱", "3 부스팅"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, default=HERE / "출력" / "phase3_holdout_pred.csv")
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.pred, index_col=0)
    y = d.y_split.values.astype(int); ev = d.event_id.values
    s = {ln: d[ln].values for ln in LAYERS}
    # Phase3_홀드아웃.evaluate 와 같은 난수열(시드, 첫 번째 세로축)로 같은 재표집을 다시 만든다
    rng = np.random.default_rng(SEED)
    uniq = np.unique(ev); ev_idx = {e: np.where(ev == e)[0] for e in uniq}
    boot = {ln: {b: [] for b in BUDGETS} for ln in LAYERS}
    for _ in range(B_BOOT):
        idx = np.concatenate([ev_idx[e] for e in rng.choice(uniq, size=len(uniq), replace=True)])
        for ln in LAYERS:
            for b in BUDGETS:
                boot[ln][b].append(capture(y[idx], s[ln][idx], b))
    boot = {ln: {b: np.array(v) for b, v in bb.items()} for ln, bb in boot.items()}
    pt = {ln: {b: capture(y, s[ln], b) for b in BUDGETS} for ln in LAYERS}

    L = []; o = L.append
    o("# 홀드아웃 — 두 비교를 한꺼번에 봤을 때 (추가 탐색: 개봉 뒤 사후 점검, 사전 고정 아님)")
    o(""); o(f"생성: `30_분석/홀드아웃_다중성.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 저장된 홀드아웃 예측값 {len(d):,}라운드만 사용(재학습 없음). 부트스트랩은 개봉 때와 같은 시드·같은 재표집(B = {B_BOOT}).")
    o(""); o("| 비교 (단일 지표 대비) | 예산 | 차이 %p | 95% 구간 (개봉 보고서와 같아야 함) | 97.5% 구간 (두 비교 동시, 본페로니) | 차이 > 0 인 재표집 비율 |")
    o("|---|---:|---:|---|---|---:|")
    for ln in ("2 로지스틱", "3 부스팅"):
        for b in BUDGETS:
            dist = boot[ln][b] - boot["1 단일 지표"][b]
            dd = pt[ln][b] - pt["1 단일 지표"][b]
            l95, h95 = np.percentile(dist, [2.5, 97.5]); l975, h975 = np.percentile(dist, [1.25, 98.75])
            fl = "**" if l975 > 0 else ""
            o(f"| {ln} | {int(b*100)}% | {100*dd:+.1f} | {100*l95:+.1f} ~ {100*h95:+.1f} | {fl}{100*l975:+.1f} ~ {100*h975:+.1f}{fl} | {100*(dist > 0).mean():.1f}% |")
    o("")
    dist = boot["3 부스팅"][0.2] - boot["1 단일 지표"][0.2]
    l975 = np.percentile(dist, 1.25)
    o("## 읽는 법")
    o(""); o(f"- 사전 규칙의 주 기준은 예산 20% 다. 부스팅의 20% 차이를 두 비교 동시 기준(97.5% 구간)으로 보면 하한이 {100*l975:+.1f}%p — " + ("**0 을 넘는다.** '둘 중 통과한 쪽을 골랐다'는 점을 감안해도 부스팅의 이득은 남는다." if l975 > 0 else "**0 을 넘지 못한다.** '둘 중 통과한 쪽을 골랐다'는 점을 감안하면 부스팅의 20% 이득은 확정적이라고 말할 수 없다."))
    o("- 굵은 글씨 = 97.5% 구간이 0 을 넘음. 5%·10% 예산은 사전 규칙의 보조 기준이다.")
    o("- 이 표는 개봉 뒤에 만든 추가 탐색이다. 11/29 에 이 표를 근거로 최종 모형을 부스팅으로 바꿨으나 결과를 본 뒤의 변경이어서 12/07 에 철회했다(의사결정_기록 §29). 주 모형은 사전 명세대로 로지스틱이다.")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
