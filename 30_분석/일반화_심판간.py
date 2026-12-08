"""
일반화_심판간.py — A2: 심판 1명 제외 교차검증. 학습에 없던 심판의 라운드에서도 모델이 통하나 (§25-1)

대상 심판: 2023년 이전 학습 구간에서 라운드 ≥ 100 인 심판. 각 심판 j 에 대해
    학습 = j 가 들어가지 않은 라운드 전부,  평가 = j 가 들어간 라운드
층: 1 단일 지표(학습 불필요) / 2 로지스틱 5변수 / 3 부스팅 (§21-5 에서 5겹 모두 선택된 설정 lr 0.03, 잎 7 고정 — 재튜닝 없음)
비교 기준: 같은 평가 라운드에 대한 이벤트 CV OOF 예측(phase3_oof_event.csv) — "새 심판" 효과 = 심판 제외 성능 − 이벤트 CV 성능
보고: 심판별 값은 분포(중앙값·사분위)로만. 개인 지목 없음.

    python 30_분석/일반화_심판간.py --data ... --panel 30_분석/출력/panel_judge_round.csv \
        --oof 30_분석/출력/phase3_oof_event.csv --report 10_일자별/2026-10-21/일반화_심판간.md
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
import mmadata as md  # noqa: E402
from Phase3_사다리 import CUTOFF_YEAR, L2_VARS, SEED, build, capture  # noqa: E402

MIN_ROUNDS = 100
BUDGET = 0.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--oof", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    F, meta = build(a.data, a.panel)
    keep = (meta.year < CUTOFF_YEAR).values
    F, meta = F[keep], meta[keep]
    y = meta.y_split.values.astype(int)
    feat23 = [c for c in F.columns if c != "kd_any"]
    oof = pd.read_csv(a.oof, index_col=0).reindex(F.index)

    raw = md.load(a.data)
    L3 = md.subset(raw, "L1", "L2", "L3")
    jr = L3[L3.round_key.isin(F.index)].groupby("judge_id")["round_key"].apply(set)
    judges = [j for j, s in jr.items() if len(s) >= MIN_ROUNDS]
    rows = []
    for j in judges:
        te = F.index.isin(jr[j]); tr = ~te
        res = {"judge": j, "n_eval": int(te.sum()), "split_rate": float(y[te].mean())}
        s1 = -F.sig_close.values[te]
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(F[tr][L2_VARS], y[tr])
        s2 = lr.predict_proba(F[te][L2_VARS])[:, 1]
        gb = HistGradientBoostingClassifier(learning_rate=0.03, max_leaf_nodes=7, max_iter=200, min_samples_leaf=40, random_state=SEED).fit(F[tr][feat23], y[tr])
        s3 = gb.predict_proba(F[te][feat23])[:, 1]
        for name, s_, cv_col in (("1", s1, "1 단일 지표"), ("2", s2, "2 로지스틱"), ("3", s3, "3 부스팅")):
            res[f"auc_{name}"] = roc_auc_score(y[te], s_)
            res[f"cap_{name}"] = capture(y[te], s_, BUDGET)
            res[f"cvauc_{name}"] = roc_auc_score(y[te], oof[cv_col].values[te])
            res[f"cvcap_{name}"] = capture(y[te], oof[cv_col].values[te], BUDGET)
        npos = y[te].sum(); k = max(1, int(round(te.sum() * BUDGET)))
        res["extra2_per100"] = (res["cap_2"] - res["cap_1"]) * npos / k * 100
        res["extra3_per100"] = (res["cap_3"] - res["cap_1"]) * npos / k * 100
        res["cv_extra2_per100"] = (res["cvcap_2"] - res["cvcap_1"]) * npos / k * 100
        res["cv_extra3_per100"] = (res["cvcap_3"] - res["cvcap_1"]) * npos / k * 100
        rows.append(res)
    d = pd.DataFrame(rows)

    def q(col):
        v = d[col]; return f"{v.median():.3f} ({v.quantile(.25):.3f}~{v.quantile(.75):.3f})"
    def qp(col):
        v = 100 * d[col]; return f"{v.median():.1f}% ({v.quantile(.25):.1f}~{v.quantile(.75):.1f})"
    def qn(col):
        v = d[col]; return f"{v.median():+.1f} ({v.quantile(.25):+.1f}~{v.quantile(.75):+.1f})"

    L = []; o = L.append
    o("# A2. 심판 1명 제외 교차검증 — 학습에 없던 심판에게도 통하나")
    o(""); o(f"생성: `30_분석/일반화_심판간.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 시드 {SEED}.")
    o(""); o(f"대상: {CUTOFF_YEAR - 1}년 이전 학습 구간 {len(F):,}라운드에서 라운드 ≥ {MIN_ROUNDS} 인 심판 **{len(judges)}명**. 평가 라운드 수 중앙값 {int(d.n_eval.median())} (범위 {int(d.n_eval.min())}~{int(d.n_eval.max())}). 심판별 값은 분포로만 보고하고 개인은 지목하지 않는다.")
    o(""); o("## 1. 심판 제외 vs 이벤트 CV — 같은 평가 라운드에서 (중앙값, 사분위)")
    o(""); o("| 층 | AUC: 심판 제외 | AUC: 이벤트 CV | 예산 20% 포착: 심판 제외 | 예산 20% 포착: 이벤트 CV |"); o("|---|---:|---:|---:|---:|")
    for name, lab in (("1", "1 단일 지표"), ("2", "2 로지스틱"), ("3", "3 부스팅")):
        o(f"| {lab} | {q(f'auc_{name}')} | {q(f'cvauc_{name}')} | {qp(f'cap_{name}')} | {qp(f'cvcap_{name}')} |")
    o(""); o("단일 지표는 학습이 없으므로 두 열이 같아야 하고, 같다(검산). 2·3층에서 '심판 제외' 열이 '이벤트 CV' 열보다 낮은 만큼이 **새 심판 효과**다.")
    o(""); o("## 2. 단일 지표 대비 100라운드당 추가 포착 (예산 20%)")
    o(""); o("| 층 | 심판 제외 | 이벤트 CV |"); o("|---|---:|---:|")
    o(f"| 2 로지스틱 − 1 | {qn('extra2_per100')} | {qn('cv_extra2_per100')} |")
    o(f"| 3 부스팅 − 1 | {qn('extra3_per100')} | {qn('cv_extra3_per100')} |")
    o(""); o(f"심판 제외에서 추가 포착이 양(+)인 심판 비율: 로지스틱 {100 * (d.extra2_per100 > 0).mean():.0f}%, 부스팅 {100 * (d.extra3_per100 > 0).mean():.0f}%.")
    o(""); o("## 3. 심판별 산포 (지목 없이)")
    o(""); o(f"- 심판별 갈림 비율: 중앙값 {100 * d.split_rate.median():.1f}%, 사분위 {100 * d.split_rate.quantile(.25):.1f}~{100 * d.split_rate.quantile(.75):.1f}%")
    o(f"- 심판별 로지스틱 AUC(심판 제외) 표준편차 {d.auc_2.std():.3f}, 부스팅 {d.auc_3.std():.3f}")
    o(f"- 심판 제외 AUC 와 이벤트 CV AUC 의 차이(새 심판 효과) 중앙값: 로지스틱 {(d.auc_2 - d.cvauc_2).median():+.3f}, 부스팅 {(d.auc_3 - d.cvauc_3).median():+.3f}")
    o(""); o("## 4. 읽는 법")
    o(""); o("- 해당 심판이 참여한 라운드를 학습에서 제외한 평가에서 성능 저하가 작으면, 분석에 포함된 심판 사이의 이전 가능성을 지지한다. 모델이 어떤 정보를 학습했는지나 심판 효과가 없다는 것까지 입증하지는 않는다. 분할의 세부(경기·이벤트 겹침)는 `자료사용_이력.md` 4절.")
    o("- 평가 라운드는 심판 j 가 본 라운드이므로 다른 두 심판은 학습에 들어 있을 수 있다. '완전히 새 패널'은 아니다(심판이 353명이라 3명 전부 미학습인 분할은 표본이 안 남는다).")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    d.drop(columns=["judge"]).describe().to_csv(a.report.with_name("일반화_심판간_분포.csv"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
