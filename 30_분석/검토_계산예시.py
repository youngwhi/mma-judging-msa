"""
검토_계산예시.py — 갈림·소수의견·'결과 민감 라운드' 계산을 원자료 행으로 손으로 따라갈 수 있게 보이는 예시 (교수님 7번)

mmadata 를 거치지 않고 scores_long.csv 원본 행에서 직접 다시 계산해, 파이프라인 값과 일치하는지 대조한다.
예시 경기 3개(스플릿 1, 만장일치이되 라운드 갈림 있음 1, 결과 민감 라운드 포함 1)를 고정 시드로 뽑는다.

    python 30_분석/검토_계산예시.py --data 20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --labels 40_산출물/검토용_2026-10/labels_L3_rounds.csv --out 40_산출물/검토용_2026-10/계산_예시.md
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261018


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    s = pd.concat([pd.read_csv(Path(d) / "scores_long.csv") for d in a.data]).drop_duplicates(["decision_id", "judge_id", "round"])
    dec = pd.concat([pd.read_csv(Path(d) / "decisions.csv") for d in a.data]).drop_duplicates("decision_id").set_index("decision_id")
    s["diff"] = s.score_a - s.score_b          # a = 경기 승자 (키매칭 §13-F 에서 100% 확인)
    s["round_key"] = s.decision_id.astype(str) + "_R" + s["round"].astype(str)
    lab = pd.read_csv(a.labels).set_index("round_key")
    L3keys = set(lab.index)

    # ── 원자료에서 직접 재계산 (파이프라인과 독립) ──
    s3 = s[s.round_key.isin(L3keys)]
    g = s3.groupby("round_key")["diff"]
    n_valid = g.apply(lambda x: int((x != 0).sum()))
    assert (n_valid == 3).all(), "L3 인데 유효 심판 3 아님"
    pos = g.apply(lambda x: int((x > 0).sum())); neg = g.apply(lambda x: int((x < 0).sum()))
    split_re = (pos > 0) & (neg > 0)
    mism = (split_re.astype(int) != lab.y_split.reindex(split_re.index)).sum()
    rate_re = split_re.mean()
    # 소수의견 행
    maj_sign = np.sign(pos - neg)
    s3 = s3.join(maj_sign.rename("maj"), on="round_key")
    s3["minority"] = (np.sign(s3["diff"]) != s3["maj"]).astype(int)
    minority_rate = s3.minority.mean()
    # 카드 합·결과 민감
    card = s3.groupby(["decision_id", "judge_id"])["diff"].sum()

    def sensitive(rk):
        f = s3[s3.round_key == rk]
        if not split_re[rk]:
            return False
        fid = f.decision_id.iloc[0]; m = f.maj.iloc[0]
        for _, r in f[f.minority == 1].iterrows():
            new = card.loc[(fid, r.judge_id)] - r["diff"] + m * abs(r["diff"])
            if np.sign(new) != np.sign(card.loc[(fid, r.judge_id)]):
                return True
        return False

    L = []; o = L.append
    o("# 계산 예시 — 원자료 행에서 손으로 따라가는 갈림·소수의견·결과 민감 라운드")
    o(""); o(f"생성: `30_분석/검토_계산예시.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 파이프라인(mmadata)과 **독립적으로** scores_long.csv 에서 다시 계산했다.")
    o("")
    o("## 0. 정의")
    o("")
    o("- 행 = (경기, 심판, 라운드). `diff` = 승자 점수 − 패자 점수 (10-9 → +1, 9-10 → −1, 10-8 → +2, 10-10 → 0). 승자 = 공식 승자(a).")
    o("- **갈린 라운드** (y = 1): 세 심판의 `diff` 부호에 + 와 − 가 모두 있음. 폭만 다른 경우(+1, +1, +2)는 y = 0.")
    o("- **소수의견 행**: 그 라운드의 다수 부호와 다른 부호를 준 심판 행. 2-1 라운드마다 정확히 1행.")
    o("- **결과 민감 라운드** (교수님 용어): 갈린 라운드에서 소수 심판이 같은 폭으로 다수 쪽에 채점했다고 가정했을 때 **그 심판의 카드 합 부호가 바뀌는** 라운드. 경기 승자가 바뀌는지는 보지 않는다(카드 1장 기준).")
    o("")
    o("## 1. 전체 재계산 대조 (파이프라인 vs 원자료 직접 계산)")
    o(""); o("| 항목 | 원자료 직접 계산 | 파이프라인(labels_L3_rounds) | 일치 |"); o("|---|---:|---:|---|")
    o(f"| L3 라운드 수 | {len(split_re):,} | {len(lab):,} | {'○' if len(split_re) == len(lab) else '×'} |")
    o(f"| 갈린 라운드 | {int(split_re.sum()):,} ({100 * rate_re:.1f}%) | {int(lab.y_split.sum()):,} ({100 * lab.y_split.mean():.1f}%) | {'○ (라운드별 불일치 ' + str(int(mism)) + ')' if mism == 0 else '× 불일치 ' + str(int(mism))} |")
    o(f"| 소수의견률 (행 기준) | {100 * minority_rate:.2f}% | 갈림 비율 × 1/3 = {100 * rate_re / 3:.2f}% | {'○' if abs(minority_rate - rate_re / 3) < 1e-9 else '×'} |")
    o("")
    # ── 예시 경기 3개 ──
    rng = np.random.default_rng(SEED)
    fight_split = s3.groupby("decision_id").apply(lambda f: np.sign(f.groupby("judge_id")["diff"].sum()))
    kind = fight_split.groupby(level=0).apply(lambda x: "스플릿" if (x > 0).sum() == 2 and (x < 0).sum() == 1 else ("만장일치" if (x > 0).sum() == 3 else "기타"))
    rounds_by_fight = split_re.groupby(s3.drop_duplicates("round_key").set_index("round_key").decision_id).sum()
    sens = {rk: sensitive(rk) for rk in split_re[split_re].index}
    sens_fights = set(s3[s3.round_key.isin([k for k, v in sens.items() if v])].decision_id)
    cand1 = [f for f in kind[kind == "스플릿"].index if rounds_by_fight.get(f, 0) >= 1]
    cand2 = [f for f in kind[kind == "만장일치"].index if rounds_by_fight.get(f, 0) >= 1]
    cand3 = [f for f in sens_fights if kind.get(f) == "스플릿"]
    picks = [("스플릿 판정 경기", rng.choice(cand1)), ("만장일치 판정이지만 라운드가 갈린 경기", rng.choice(cand2)), ("결과 민감 라운드가 있는 경기", rng.choice(cand3))]
    o("## 2. 예시 경기 (시드 20261018 로 무작위 추출)")
    for title, fid in picks:
        f = s3[s3.decision_id == fid].sort_values(["round", "judge_id"])
        d = dec.loc[fid]
        o(""); o(f"### {title} — decision_id {fid}: {d.winner} vs {d.loser} ({d.event_date}, {d.event_name})")
        o(""); o("| 라운드 | 심판 | 점수 (승자-패자) | diff | 라운드 다수 부호 | 소수의견 |"); o("|---|---|---|---:|---:|---|")
        for _, r in f.iterrows():
            o(f"| R{int(r['round'])} | {r.judge_name} | {int(r.score_a)}-{int(r.score_b)} | {int(r['diff']):+d} | {int(r.maj):+d} | {'●' if r.minority else ''} |")
        o("")
        rk_list = sorted(f.round_key.unique(), key=lambda k: int(k.split("_R")[1]))
        o("라운드별: " + ", ".join(f"R{k.split('_R')[1]} {'갈림' if split_re[k] else '일치'}{' · 결과 민감' if sens.get(k) else ''}" for k in rk_list))
        c = f.groupby(["judge_id", "judge_name"])["diff"].sum()
        o("카드 합(diff 합): " + ", ".join(f"{jn} {v:+d}" for (jid, jn), v in c.items()) + f" → 판정 유형 {kind[fid]}")
        for k in rk_list:
            if sens.get(k):
                fr = f[(f.round_key == k) & (f.minority == 1)]
                for _, r in fr.iterrows():
                    new = card.loc[(fid, r.judge_id)] - r["diff"] + r.maj * abs(r["diff"])
                    o(f"결과 민감 확인 — R{k.split('_R')[1]} 소수 심판 {r.judge_name}: 카드 합 {int(card.loc[(fid, r.judge_id)]):+d} → 같은 폭으로 다수 쪽에 채점했다면 {int(new):+d} (부호 {'바뀜' if np.sign(new) != np.sign(card.loc[(fid, r.judge_id)]) else '유지'})")
    o("")
    o(f"## 3. 결과 민감 라운드 전체 수 (원자료 재계산): {sum(sens.values()):,} / 갈린 라운드 {int(split_re.sum()):,} = {100 * sum(sens.values()) / split_re.sum():.1f}%")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:22]))
    print("...", a.out)


if __name__ == "__main__":
    main()
