#!/usr/bin/env python3
"""
동기사례.py — 최종보고서·발표의 동기 사례 한 경기를 원자료에서 표로 뽑는다 (심판은 A/B/C 로 가린다)

    python 30_분석/동기사례.py --data <dir1> <dir2> --fight 6740 --report 10_일자별/2026-11-29/동기사례_6740.md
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
import mmadata as md  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--fight", type=int, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    df = md.load(a.data); f = df[df.decision_id == a.fight].copy()
    assert len(f), "경기 없음"
    A, B = f.fighter_a.iloc[0], f.fighter_b.iloc[0]
    judges = sorted(f.judge_id.unique()); lab = {j: "ABC"[i] for i, j in enumerate(judges)}
    piv = f.pivot_table(index="judge_id", columns="round", values="diff_raw", aggfunc="first")
    rounds = list(piv.columns)
    card = piv.sum(axis=1)
    pan = pd.read_csv(HERE / "출력" / "panel_judge_round.csv"); pr = pan[pan.decision_id == a.fight].drop_duplicates("round").set_index("round")
    oof = pd.read_csv(HERE / "출력" / "phase3_oof_event.csv", index_col=0)
    oof["rank3"] = 1 - oof["3 부스팅"].rank(pct=True); oof["rank2"] = 1 - oof["2 로지스틱"].rank(pct=True); oof["rank1"] = 1 - oof["1 단일 지표"].rank(pct=True)
    ext = pd.read_csv(HERE / "출력" / "외부판정_경기.csv", index_col=0)

    L = []; o = L.append
    o(f"# 동기 사례 — {f.event_name.iloc[0]} ({f.date.iloc[0]:%Y-%m-%d})")
    o(""); o(f"생성: `30_분석/동기사례.py --fight {a.fight}`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 심판은 A/B/C 로 가렸다(개인 지목 없음). a = {A}(공식 승자), b = {B}.")
    o(""); o("## 1. 심판별 라운드 채점 (+ = a 쪽, − = b 쪽, 숫자는 점수차)")
    o(""); o("| 심판 | " + " | ".join(f"{r}R" for r in rounds) + " | 카드 합 | 카드 승자 |"); o("|---|" + "---:|" * len(rounds) + "---:|---|")
    for j in judges:
        o(f"| {lab[j]} | " + " | ".join(f"{int(piv.loc[j, r]):+d}" for r in rounds) + f" | {int(card[j]):+d} | {A if card[j] > 0 else B if card[j] < 0 else '무승부'} |")
    maj = np.sign(np.sign(piv).sum(axis=0)); nsplit = int((np.sign(piv).nunique(axis=0) > 1).sum())
    o("| 라운드 다수 | " + " | ".join("a" if m > 0 else "b" for m in maj) + " | | |")
    na, nb = int((card > 0).sum()), int((card < 0).sum())
    o(""); o(f"- 공식 결과(카드 다수결): {A if na > nb else B} — 카드 {max(na, nb)}-{min(na, nb)}. 카드 합의 범위: {int(card.min()):+d} ~ {int(card.max()):+d} (심판 간 최대 {int(card.max() - card.min())}점 차).")
    o(f"- 심판이 갈린 라운드: **{len(rounds)}라운드 중 {nsplit}라운드**.")
    ra, rb = int((maj > 0).sum()), int((maj < 0).sum())
    o(f"- 라운드별 다수결로 다시 합하면(합의 채점): a {ra}라운드, b {rb}라운드 → **{A if ra > rb else B}** 승. " + ("공식 결과와 **다르다.**" if (ra > rb) != (na > nb) else "공식 결과와 같다."))
    o(""); o("## 2. 한 라운드, 한 심판만 달랐다면")
    o(""); o("| 라운드 | 소수 심판 | 그 심판 카드 (원래 → 다수 쪽으로 채점했다면) | 경기 결과 |"); o("|---|---|---|---|")
    for r in rounds:
        col = np.sign(piv[r])
        if col.nunique() == 1:
            continue
        m = maj[r]; jm = col[col != m].index[0]
        new = card.copy(); new[jm] = card[jm] - piv.loc[jm, r] + m * abs(piv.loc[jm, r])
        na2, nb2 = int((new > 0).sum()), int((new < 0).sum())
        res = A if na2 >= 2 else B if nb2 >= 2 else "무승부"
        o(f"| {r}R | {lab[jm]} | {int(card[jm]):+d} → {int(new[jm]):+d} | {res}" + (" (**승자 바뀜**)" if res != (A if na > nb else B) else " (같음)") + " |")
    o(""); o("## 3. 라운드별 객관 지표와 모델이 본 위험")
    o(""); o("| 라운드 | 유효타 a-b | 테이크다운 a-b | 컨트롤(초) a-b | 넉다운 a-b | 심판 갈림 | 로지스틱 예측 확률 | 로지스틱 순위 (상위 %) | 부스팅 순위 (상위 %) | 단일 지표 순위 (상위 %) |"); o("|---|---|---|---|---|:--:|---:|---:|---:|---:|")
    for r in rounds:
        k = f"{a.fight}_R{r}"; x = pr.loc[r]
        sp = "○" if np.sign(piv[r]).nunique() > 1 else ""
        if k in oof.index:
            t = f"{100*oof.loc[k, '2 로지스틱']:.1f}% | {100*oof.loc[k, 'rank2']:.0f}% | {100*oof.loc[k, 'rank3']:.0f}% | {100*oof.loc[k, 'rank1']:.0f}%"
        else:
            t = "— | — | — | —"
        o(f"| {r}R | {int(x.significant_strikes_landed_a)}-{int(x.significant_strikes_landed_b)} | {int(x.takedown_successful_a)}-{int(x.takedown_successful_b)} | {int(x.control_time_a)}-{int(x.control_time_b)} | {int(x.knockdowns_a)}-{int(x.knockdowns_b)} | {sp} | {t} |")
    o(""); o(f"예측 확률은 이 경기를 학습에 넣지 않은 교차검증 예측(OOF)이다. 전체 라운드의 평균 갈림 비율은 {100*oof.y_split.mean():.1f}%. '상위 20%' 안이면 예산 20% 로 골랐을 때 포함되는 라운드다.")
    if a.fight in ext.index:
        e = ext.loc[a.fight]
        o(""); o("## 4. 외부 평가")
        o(""); o(f"- 매체 스코어카드 {int(e.media_n)}건: 승자 쪽 {int(e.media_for_winner)}, 패자 쪽 {int(e.media_for_loser)}, 나머지 무승부.")
        o(f"- 팬 라운드 다수결 카드: {'승자 쪽' if e.fan_card > 0 else '패자 쪽' if e.fan_card < 0 else '무승부'}.")
    # 대시보드·발표용 표 (심판은 A/B/C, 2026-12-07 추가)
    rows_ = []
    for r in rounds:
        k = f"{a.fight}_R{r}"; x = pr.loc[r]
        row = {"round": int(r)}
        for j in judges:
            row[f"judge_{lab[j]}"] = A if piv.loc[j, r] > 0 else B
        row.update(sig_a=int(x.significant_strikes_landed_a), sig_b=int(x.significant_strikes_landed_b),
                   td_a=int(x.takedown_successful_a), td_b=int(x.takedown_successful_b),
                   ctrl_a=int(x.control_time_a), ctrl_b=int(x.control_time_b), kd_a=int(x.knockdowns_a), kd_b=int(x.knockdowns_b),
                   split=int(np.sign(piv[r]).nunique() > 1))
        for col, nm in (("rank2", "logit"), ("rank3", "boost"), ("rank1", "single")):
            row[f"{nm}_top_pct"] = round(100 * oof.loc[k, col], 1) if k in oof.index else np.nan
        row["logit_prob"] = round(100 * oof.loc[k, "2 로지스틱"], 1) if k in oof.index else np.nan
        rows_.append(row)
    pd.DataFrame(rows_).assign(event=f.event_name.iloc[0], date=f"{f.date.iloc[0]:%Y-%m-%d}", fighter_a=A, fighter_b=B,
                               **{f"card_{lab[j]}": int(card[j]) for j in judges}).to_csv(
        HERE / "출력" / f"동기사례_{a.fight}.csv", index=False, encoding="utf-8-sig")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
