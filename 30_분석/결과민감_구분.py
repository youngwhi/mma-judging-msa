#!/usr/bin/env python3
"""
결과민감_구분.py — '결과 민감 라운드 733' 을 교수님 2차 피드백(§24, 항목 "733 구분") 대로 쪼갠다.

무엇을: 갈린 라운드(2-1) 1,987개 각각에 대해 "소수 심판이 그 라운드를 같은 폭으로 다수 쪽에 채점했다면"
       (W04 표 각주의 가정) 그 심판의 카드 합이 바뀌는지(=733 의 정의) 를 다시 세고, 바뀌는 경우를
         ① 경기 승자 변경 (3장 카드의 다수가 바뀜)
         ② 스플릿→만장일치 (소수 심판 카드가 나머지 둘과 같아짐; 승자 불변)
         ③ 만장일치→스플릿 (소수 심판 카드가 나머지 둘과 달라짐; 승자 불변)
         ④ 그 외 (카드가 무승부가 되거나 무승부에서 벗어남 등; 판정 유형만 바뀜)
       으로 구분한다. 카드 합은 두 기준으로 센다:
         (A) L3 라운드만 (9/9·10/18 계산과 같음 — 733 재현 확인용)
         (B) 원본의 그 경기 전 라운드 (실제 카드; 10-10 라운드와 3인 미만 라운드 포함)

    python 30_분석/결과민감_구분.py --data 20_원본보관/데이터원본/mmadecisions_2014-2024 \
        20_원본보관/데이터원본/mmadecisions_2025-2026 --out 10_일자별/2026-10-30/결과민감_구분.md
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmadata as md  # noqa: E402

CATS = ["① 판정 결과 변경(승자·무승부)", "② 스플릿→만장일치", "③ 만장일치→스플릿", "④ 그 외(무승부 관련)"]


def verdict(signs):
    """3장 카드 부호 → 판정. 카드 3장 중 2장 이상이 한쪽이면 그쪽 승, 아니면 무승부(다수 무승부·스플릿 무승부 포함)."""
    na, nb = int((signs > 0).sum()), int((signs < 0).sum())
    return "a" if na >= 2 else "b" if nb >= 2 else "draw"


def classify(sp, card):
    """sp: 갈린 라운드의 심판×라운드 행(소수의견 표시), card: (decision_id, judge_id) → 카드 합."""
    rows = []
    for rk, f in sp.groupby("round_key"):
        fid = f.decision_id.iloc[0]
        maj = np.sign(f.n_a.iloc[0] - 1.5)              # n_a=2 → +1 (a 다수), n_a=1 → −1
        m = f[f.minority == 1].iloc[0]
        judges = f.judge_id.tolist()
        before = np.array([card.get((fid, j), np.nan) for j in judges], float)
        if np.isnan(before).any():
            continue
        after = before.copy()
        i = judges.index(m.judge_id)
        after[i] = before[i] - m.diff_raw + maj * abs(m.diff_raw)
        chg = np.sign(after[i]) != np.sign(before[i])
        cat = None
        if chg:
            vb, va = verdict(np.sign(before)), verdict(np.sign(after))
            others = np.sign(np.delete(before, i))
            if vb != va:
                cat = CATS[0]
            elif np.sign(after[i]) != 0 and np.sign(before[i]) != 0:
                cat = CATS[1] if (others == np.sign(after[i])).all() else CATS[2] if (others == np.sign(before[i])).all() else CATS[3]
            else:
                cat = CATS[3]
        rows.append(dict(round_key=rk, decision_id=fid, judge_id=m.judge_id, width=abs(m.diff_raw),
                         min_vs_winner=("반대" if np.sign(m.diff_raw) < 0 else "지지"),
                         sensitive=bool(chg), category=cat, verdict_before=verdict(np.sign(before)), verdict_after=verdict(np.sign(after))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    df = md.load(a.data)
    L3 = md.subset(df, "L1", "L2", "L3").copy()
    L3["fav_a"] = (L3.diff_raw > 0).astype(int)
    L3["n_a"] = L3.groupby("round_key")["fav_a"].transform("sum")
    sp = L3[L3.n_a.isin([1, 2])].copy()
    sp["minority"] = np.where(sp.n_a == 2, 1 - sp.fav_a, sp.fav_a)

    card_A = L3.groupby(["decision_id", "judge_id"])["diff_raw"].sum().to_dict()
    full = df[df.decision_id.isin(sp.decision_id.unique())]
    card_B = full.groupby(["decision_id", "judge_id"])["diff_raw"].sum().to_dict()
    resA, resB = classify(sp, card_A), classify(sp, card_B)
    # 카드 기준 A/B 가 다른 경기: L3 밖 라운드(10-10 또는 3인 미만)가 있는 경기
    fights = sp.decision_id.unique()
    n_fights_extra = full[~full.round_key.isin(L3.round_key)].decision_id.nunique()

    L = []; o = L.append
    o("# 결과 민감 라운드 733 의 구분 — 경기 승자 변경 / 스플릿→만장일치 / 만장일치→스플릿")
    o(""); o(f"생성: `30_분석/결과민감_구분.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음.")
    o(""); o("## 0. 결론")
    nA, nB = int(resA.sensitive.sum()), int(resB.sensitive.sum())
    o(f"- 갈린 라운드 {len(sp.round_key.unique()):,}개 (경기 {len(fights):,}). 가정: 소수 심판이 그 라운드를 **같은 폭으로 다수 쪽에** 채점. 소수 심판의 폭 분포: {resA.width.value_counts().sort_index().to_dict()} (1점 = {100*(resA.width==1).mean():.1f}%).")
    o(f"- (A) L3 라운드만으로 카드를 합하면 결과 민감 **{nA}** ({100*nA/len(resA):.1f}%) — 9/9·10/18 의 733 {'재현' if nA == 733 else '불일치'}.")
    o(f"- (B) 원본 전 라운드로 카드를 합하면(실제 카드) **{nB}** ({100*nB/len(resB):.1f}%). A 와 B 가 다를 수 있는 경기(L3 밖 라운드 보유) {n_fights_extra}개.")
    cb = resB[resB.sensitive].category.value_counts().reindex(CATS).fillna(0).astype(int)
    ca = resA[resA.sensitive].category.value_counts().reindex(CATS).fillna(0).astype(int)
    o(f"- (B) 기준 구분: " + ", ".join(f"{c} {cb[c]} ({100*cb[c]/nB:.1f}%)" for c in CATS) + ".")
    o(f"- **판정 결과(승자 또는 무승부)가 바뀌는 라운드는 {cb[CATS[0]]}개 (경기 {resB[resB.category==CATS[0]].decision_id.nunique()}개)**. 분모별: 결과 민감 {nB} 중 {100*cb[CATS[0]]/nB:.1f}%, 갈린 라운드 {len(resB):,} 중 {100*cb[CATS[0]]/len(resB):.1f}%, 3인 완비 전체 {L3.round_key.nunique():,} 중 {100*cb[CATS[0]]/L3.round_key.nunique():.2f}%. 실제 판정 오류가 아니라 가정한 점수 변경에 따라 경기 결과가 달라지는 라운드다. 나머지는 판정 유형(만장일치/스플릿)만 바뀐다.")
    tr0 = resB[resB.sensitive].groupby(["verdict_before", "verdict_after"]).size()
    ab = int(tr0.get(("a", "b"), 0)) + int(tr0.get(("b", "a"), 0))
    o(f"- ① 의 내역: 승자 교체(a↔b) **{ab}**, 무승부↔승자 {cb[CATS[0]] - ab} (a/b 는 fighter_a/fighter_b; 승자 있는 경기는 a = 승자, 무승부 경기는 a = 첫 번째 선수).")
    o(""); o("## 1. 구분표")
    o(""); o("| 구분 | (A) L3 카드 | (B) 실제 카드 | (B) 경기 수 |"); o("|---|---:|---:|---:|")
    for c in CATS:
        o(f"| {c} | {ca[c]} | {cb[c]} | {resB[resB.category==c].decision_id.nunique()} |")
    o(f"| 합계(결과 민감) | {nA} | {nB} | {resB[resB.sensitive].decision_id.nunique()} |")
    o(f"| 민감하지 않음(카드 승자 불변) | {len(resA)-nA} | {len(resB)-nB} | — |")
    o(""); o("## 2. 소수 심판이 경기 승자에 반대했는가 × 민감 여부 (B)")
    ct = pd.crosstab(resB.min_vs_winner, resB.sensitive)
    o(""); o("| 소수 심판의 라운드 선택 (a = 승자; 무승부 경기는 fighter_a) | 카드 불변 | 카드 변경 | 합 |"); o("|---|---:|---:|---:|")
    for k in ct.index:
        o(f"| a 에 {k} | {ct.loc[k].get(False,0)} | {ct.loc[k].get(True,0)} | {ct.loc[k].sum()} |")
    o(""); o("> 승자에 '반대'한 소수 심판의 카드가 바뀌면 그 카드는 나머지 둘 쪽으로 간다(②). 승자를 '지지'한 소수 심판의 카드가 바뀌면 승자에서 멀어지므로 ① 또는 ③ 이다.")
    o(""); o("## 3. 판정 유형 전후 (B, 민감 라운드만)")
    tr = resB[resB.sensitive].groupby(["verdict_before", "verdict_after"]).size()
    o(""); o("| 전 | 후 | 라운드 |"); o("|---|---|---:|")
    for (b, c), n in tr.items():
        o(f"| {b} | {c} | {n} |")
    o(""); o("## 4. 읽는 법")
    o(""); o("- 733 은 '가정한 점수 변경에 대한 결과 민감 라운드' 이지 오류 수나 재검토 편익이 아니다(교수님 2차 피드백). 같은 경기의 여러 라운드가 각각 민감할 수 있어 라운드 수 > 경기 수.")
    o("- ① 만 '승자가 바뀌는' 경우다. ②·③ 은 승자가 같고 판정 유형만 바뀐다. 보고서의 '결과 민감' 수치는 ① 과 ②③ 을 나눠 적는다.")
    o("- (A)→(B) 차이는 카드 합을 L3 라운드로만 계산했던 종전 방식의 한계다. 이후 수치는 (B) 를 쓴다.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L), encoding="utf-8")
    resB.to_csv(a.out.with_name("결과민감_구분_라운드.csv"), index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
