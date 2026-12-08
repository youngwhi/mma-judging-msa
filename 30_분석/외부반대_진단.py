"""
외부반대_진단.py — 심판 만장일치인데 외부(팬·매체)가 반대한 경기의 라운드를 Phase 3 모델은 어떻게 봤나 (사후 진단)

§22 (작업자 제기, 2026-10-13). 사전 고정된 분석이 아니라 **사후 진단**이다 — Phase 3 결과표에 섞지 않는다.
입력: Phase3 OOF 예측(2023년 이전, 홀드아웃 미포함) + 외부판정_경기.csv (팬_vs_만장일치.py)

    python 30_분석/외부반대_진단.py --oof 30_분석/출력/phase3_oof_event.csv --flags 30_분석/출력/외부판정_경기.csv \
        --panel 30_분석/출력/panel_judge_round.csv --report 10_일자별/2026-10-13/외부반대_진단.md
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", type=Path, required=True)
    ap.add_argument("--flags", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    oof = pd.read_csv(a.oof, index_col=0)
    fl = pd.read_csv(a.flags, index_col=0)
    oof["fight_id"] = oof.fight_id.astype(int)
    d = oof.join(fl, on="fight_id", how="inner")
    pan = pd.read_csv(a.panel)
    pan["round_key"] = pan.decision_id.astype(str) + "_R" + pan["round"].astype(str)
    pr = pan.drop_duplicates("round_key").set_index("round_key")
    sig_a, sig_b = pr.significant_strikes_landed_a, pr.significant_strikes_landed_b
    d["close"] = ((sig_a - sig_b).abs() / (sig_a + sig_b).replace(0, np.nan)).reindex(d.index).fillna(0)
    d["sig_tot"] = (sig_a + sig_b).reindex(d.index)
    d["ctrl_absd"] = (pr.control_time_a - pr.control_time_b).abs().reindex(d.index)

    n = len(d)
    k20 = int(round(n * 0.2))
    for ln in ("1 단일 지표", "2 로지스틱", "3 부스팅"):
        rank = np.argsort(-d[ln].values, kind="stable")
        sel = np.zeros(n, bool); sel[rank[:k20]] = True
        d[f"sel20_{ln[0]}"] = sel
    # 집단
    d["grp"] = np.select(
        [(d.kind == "만장일치") & (d.both_opp == 1), (d.kind == "만장일치") & (d.both_opp == 0) & ((d.fan_opp == 1) | (d.media_opp == 1)),
         (d.kind == "만장일치"), (d.kind == "스플릿")],
        ["만장일치·팬+매체 반대", "만장일치·한쪽만 반대", "만장일치·외부 동의", "스플릿 판정"], "기타")
    L = []; o = L.append
    o("# 외부(팬·매체)가 반대한 만장일치 경기 — Phase 3 모델의 시선 (사후 진단)")
    o(""); o(f"생성: `30_분석/외부반대_진단.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. **사후 진단**(§22) — 사전 고정 분석이 아니다.")
    o(f"표본: Phase 3 교차검증 OOF 예측이 있는 2023년 이전 라운드 중 외부 판정 플래그가 있는 경기의 라운드 **{n:,}** (경기 {d.fight_id.nunique():,}). 예산 20% = 상위 {k20:,}라운드.")
    o("")
    o("## 1. 집단별 — 모델이 준 위험도와 예산 20% 포함률")
    o(""); o("| 집단 | 경기 | 라운드 | 실제 갈림 비율 | 부스팅 평균 예측확률 | 로지스틱 평균 | 예산 20% 포함률: 단일 / 로지 / 부스팅 | 접전도 중앙값 | 활동량 중앙값 |")
    o("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in ["만장일치·외부 동의", "만장일치·한쪽만 반대", "만장일치·팬+매체 반대", "스플릿 판정"]:
        s = d[d.grp == g]
        if len(s) == 0: continue
        o(f"| {g} | {s.fight_id.nunique():,} | {len(s):,} | {100 * s.y_split.mean():.1f}% | {100 * s['3 부스팅'].mean():.1f}% | {100 * s['2 로지스틱'].mean():.1f}% | "
          f"{100 * s['sel20_1'].mean():.0f}% / {100 * s['sel20_2'].mean():.0f}% / {100 * s['sel20_3'].mean():.0f}% | {s.close.median():.2f} | {s.sig_tot.median():.0f} |")
    o("")
    # 만장일치 라운드만 (y_split=0) 안에서 비교 — 심판끼리는 안 갈린 라운드인데 외부가 반대한 경기 소속이면 모델이 더 높게 보나
    u = d[(d.kind == "만장일치") & (d.y_split == 0)]
    lab = (u.both_opp == 1).astype(int)
    o("## 2. 심판이 안 갈린 라운드(y=0)만 놓고 — '외부 반대 경기 소속'을 모델 점수가 구분하나")
    o("")
    o(f"대상: 만장일치 경기의 안 갈린 라운드 {len(u):,}, 그중 팬+매체 반대 경기 소속 {int(lab.sum()):,}.")
    o(""); o("| 점수 | AUC (외부 반대 경기 소속 vs 아님) |"); o("|---|---:|")
    for ln in ("1 단일 지표", "2 로지스틱", "3 부스팅"):
        o(f"| {ln} | {roc_auc_score(lab, u[ln].values):.3f} |")
    o("")
    o("AUC 0.5 = 모델이 이 경기들을 다른 만장일치 경기와 구분하지 못함. 라벨은 경기 단위라 라운드마다 정확하진 않다(반대 경기의 모든 라운드가 논쟁적이진 않음).")
    o("")
    # 경기 단위: 외부 반대 경기의 라운드 중 예산 20%에 하나라도 들어간 비율
    o("## 3. 경기 단위 — 외부 반대 경기 중 한 라운드라도 예산 20%에 들어간 경기")
    o(""); o("| 집단 | 경기 | 단일 지표 | 로지스틱 | 부스팅 |"); o("|---|---:|---:|---:|---:|")
    for g in ["만장일치·외부 동의", "만장일치·팬+매체 반대", "스플릿 판정"]:
        s = d[d.grp == g].groupby("fight_id")[["sel20_1", "sel20_2", "sel20_3"]].max()
        if len(s) == 0: continue
        o(f"| {g} | {len(s):,} | {100 * s.sel20_1.mean():.0f}% | {100 * s.sel20_2.mean():.0f}% | {100 * s.sel20_3.mean():.0f}% |")
    o("")
    both = d[d.grp == "만장일치·팬+매체 반대"].groupby("fight_id").agg(rounds=("y_split", "size"), split=("y_split", "sum"),
                                                                 p3=("3 부스팅", "mean"), close=("close", "median"), sel3=("sel20_3", "max"))
    o(f"## 4. 팬+매체 반대 경기 {len(both)}건 (CV 구간) — 경기별")
    o(""); o("| fight_id | 라운드 | 그중 갈린 라운드 | 부스팅 평균 확률 | 접전도 중앙값 | 예산 20% 포함 |"); o("|---|---:|---:|---:|---:|---|")
    for fid, r in both.sort_values("p3", ascending=False).iterrows():
        o(f"| {fid} | {int(r.rounds)} | {int(r.split)} | {100 * r.p3:.0f}% | {r.close:.2f} | {'○' if r.sel3 else '—'} |")
    o("")
    o("## 5. 읽는 법")
    o("")
    o("- 1절에서 '팬+매체 반대' 집단의 예측확률·포함률이 '외부 동의' 집단보다 높으면, 모델은 이 경기들을 심판 갈림 없이도 어느 정도 위험하게 보고 있다 (객관 지표상 접전이라서).")
    o("- 2절 AUC 가 0.5 근처면 모델은 이 사각을 못 본다 — 외부 평가자 기준 목표변수를 민감도 축으로 추가할 근거.")
    o("- 어느 쪽이든 이 경기들의 심판 갈림은 0 에 가깝다(정의상 만장일치). 재현성 지표가 못 잡는 치우침이며, Phase 4 오류 상관 식별 재료(§22)로 넘긴다.")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
