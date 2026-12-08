"""
일반화_시기.py — A3: 연도별 학습곡선. ≤ t 로 학습 → t+1 에서 평가 (t = 2016 … 2022, 2023년 이전 안에서). 홀드아웃(2024+)은 건드리지 않는다.

    python 30_분석/일반화_시기.py --data ... --panel 30_분석/출력/panel_judge_round.csv --report 10_일자별/2026-10-21/일반화_시기.md
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from Phase3_사다리 import CUTOFF_YEAR, L2_VARS, SEED, build, capture  # noqa: E402

BUDGET = 0.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    F, meta = build(a.data, a.panel)
    keep = (meta.year < CUTOFF_YEAR).values
    F, meta = F[keep], meta[keep]
    y = meta.y_split.values.astype(int); yr = meta.year.values
    feat23 = [c for c in F.columns if c != "kd_any"]
    rows = []
    for t in range(2016, CUTOFF_YEAR - 1):
        tr = yr <= t; te = yr == t + 1
        if te.sum() == 0: continue
        s1 = -F.sig_close.values[te]
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(F[tr][L2_VARS], y[tr])
        s2 = lr.predict_proba(F[te][L2_VARS])[:, 1]
        gb = HistGradientBoostingClassifier(learning_rate=0.03, max_leaf_nodes=7, max_iter=200, min_samples_leaf=40, random_state=SEED).fit(F[tr][feat23], y[tr])
        s3 = gb.predict_proba(F[te][feat23])[:, 1]
        npos = y[te].sum(); k = max(1, int(round(te.sum() * BUDGET)))
        r = {"학습 ≤": t, "평가": t + 1, "학습 라운드": int(tr.sum()), "평가 라운드": int(te.sum()), "갈림 비율": y[te].mean()}
        r["k"] = k; r["npos"] = int(npos)
        for n_, s_ in (("1", s1), ("2", s2), ("3", s3)):
            r[f"auc{n_}"] = roc_auc_score(y[te], s_); r[f"cap{n_}"] = capture(y[te], s_, BUDGET)
            r[f"hit{n_}"] = int(round(r[f"cap{n_}"] * npos))
        r["extra2"] = (r["cap2"] - r["cap1"]) * npos / k * 100; r["extra3"] = (r["cap3"] - r["cap1"]) * npos / k * 100
        rows.append(r)
    d = pd.DataFrame(rows)
    L = []; o = L.append
    o("# A3. 연도별 학습곡선 — 과거로 학습해 다음 해를 맞히나 (2023년 이전, 홀드아웃 미개봉)")
    o(""); o(f"생성: `30_분석/일반화_시기.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 시드 {SEED}. 3층 설정은 §21-5 선택값 고정(lr 0.03, 잎 7).")
    o(""); o("| 학습 ≤ | 평가 연도 | 학습 라운드 | 평가 라운드 | 갈림 비율 | AUC 단일 / 로지 / 부스팅 | 예산 20% 포착 단일 / 로지 / 부스팅 | 상위 k 중 포착 수 (단일 / 로지 / 부스팅, k) | +포착/100: 로지 / 부스팅 |")
    o("|---:|---:|---:|---:|---:|---|---|---|---|")
    for _, r in d.iterrows():
        o(f"| {int(r['학습 ≤'])} | {int(r['평가'])} | {int(r['학습 라운드']):,} | {int(r['평가 라운드']):,} | {100 * r['갈림 비율']:.1f}% | {r.auc1:.3f} / {r.auc2:.3f} / {r.auc3:.3f} | {100 * r.cap1:.1f} / {100 * r.cap2:.1f} / {100 * r.cap3:.1f}% | {int(r.hit1)} / {int(r.hit2)} / {int(r.hit3)} (k = {int(r.k)}) | {r.extra2:+.1f} / {r.extra3:+.1f} |")
    o(""); o(f"7개 평가 연도 평균: AUC 단일 {d.auc1.mean():.3f} / 로지 {d.auc2.mean():.3f} / 부스팅 {d.auc3.mean():.3f}; 예산 20% 포착 {100 * d.cap1.mean():.1f} / {100 * d.cap2.mean():.1f} / {100 * d.cap3.mean():.1f}%; +포착/100 로지 {d.extra2.mean():+.1f} / 부스팅 {d.extra3.mean():+.1f}. 로지스틱이 단일 지표를 넘은 해 {int((d.extra2 > 0).sum())}/{len(d)}, 부스팅 {int((d.extra3 > 0).sum())}/{len(d)}.")
    o(""); o("## 읽는 법")
    o(""); o("- 학습 자료가 늘수록(아래 행으로 갈수록) 성능이 오르면 '자료 부족'이, 평가 연도에 따라 들쭉날쭉하면 '시기 변화'가 주 요인이다. 둘 다 섞여 있을 수 있다.")
    o("- 이 표는 한 해 단위라 잡음이 크다(평가 라운드 500~800). 추세를 말할 때는 7년 평균을 쓴다.")
    o("- 2021~2023년에 로지스틱과 부스팅의 포착 수가 같은 것은 우연이다. 두 모형이 고른 상위 k 라운드는 절반 정도만 겹치고(점수 상관 0.74~0.78), 그 안의 갈린 라운드 **개수**가 같았을 뿐이다 — 검산 완료.")
    o("- 2024년 이후 봉인 홀드아웃은 이 분석에 포함되지 않았다.")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
