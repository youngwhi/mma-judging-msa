"""
팬_vs_만장일치.py — 심판 만장일치 판정 경기에서 팬 스코어카드가 반대편을 가리킨 경우가 있는가

팬 데이터는 개별 카드가 아니라 라운드별 '어느 선수에게 몇 %가 어떤 점수를 줬나'(fan_rounds.csv)뿐이다.
그래서 경기 단위 팬 판정은 **라운드 다수결 카드**로 만든다: 라운드마다 팬 다수(pct 합 최대)가 고른 선수에게
그 다수 점수(10-9 또는 10-8)를 주고 합산 → 카드 승자. 개별 팬 카드의 다수결과는 다를 수 있다(한계).

    python 30_분석/팬_vs_만장일치.py --data 20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --report 10_일자별/2026-10-13/팬_vs_만장일치.md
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()

    raw = md.load(a.data)
    L3 = md.subset(raw, "L1", "L2", "L3")
    # 경기별 심판 카드 승자 (a=승자 기준 diff_raw 합 > 0 이면 a)
    card = L3.groupby(["fight_id", "judge_id"])["diff_raw"].sum()
    fw = card.groupby("fight_id").agg(lambda s: (int((s > 0).sum()), int((s < 0).sum()), int((s == 0).sum())))
    kind = fw.map(lambda t: "만장일치" if t[0] == 3 else ("스플릿" if t[0] == 2 and t[1] == 1 else ("머저리티" if t[0] == 2 and t[2] == 1 else "기타")))
    n_rounds_judged = L3.groupby("fight_id")["round"].nunique()
    # 3인 완비 라운드가 경기의 모든 라운드인 경기만 (라운드 일부 결측 경기 제외)
    all_rounds = raw.groupby("fight_id")["round"].nunique()
    complete = (n_rounds_judged == all_rounds.reindex(n_rounds_judged.index))

    meta = L3.drop_duplicates("fight_id").set_index("fight_id")[["date", "event_name", "winner", "loser", "fighter_a", "fighter_b"]]

    # 팬 라운드 다수결
    fan = md.load_fan(a.data)
    fan["decision_id"] = fan.decision_id.astype(str)
    fan["fighter"] = fan.fighter.astype(str).str.strip()
    fan = fan[fan.decision_id.isin(meta.index)]
    # 선수 이름을 a/b 로 매핑 (scores_long 의 fighter_a/b 표기와 같음)
    fa = meta.fighter_a.astype(str).str.strip(); fb = meta.fighter_b.astype(str).str.strip()
    fan["side"] = np.where(fan.fighter == fan.decision_id.map(fa), "a",
                  np.where(fan.fighter == fan.decision_id.map(fb), "b",
                  np.where(fan.fighter.str.lower() == "draw", "draw", "기타")))
    unmapped = int((fan.side == "기타").sum())
    fan = fan[fan.side.isin(["a", "b", "draw"])]
    # 라운드별: side 별 pct 합 → 다수 side, 그 side 의 최빈 점수
    g = fan.groupby(["decision_id", "round", "side"])["pct"].sum().unstack(fill_value=0.0)
    for c in ("a", "b", "draw"):
        if c not in g.columns:
            g[c] = 0.0
    g["maj"] = np.where(g.a > g.b, "a", np.where(g.b > g.a, "b", "tie"))
    g["margin"] = (g.a - g.b).abs()
    # 다수 side 의 최빈 점수 폭 (10-9 → 1, 10-8 → 2, 10-10 → 0)
    def width(row):
        d, r, s = row.name[0], row.name[1], row["maj"]
        if s == "tie":
            return 0
        sub = fan[(fan.decision_id == d) & (fan["round"] == r) & (fan.side == s)]
        if sub.empty:
            return 1
        sc = sub.loc[sub.pct.idxmax(), "score"]
        try:
            hi, lo = [int(x) for x in str(sc).split("-")]
            return abs(hi - lo)
        except Exception:
            return 1
    g["w"] = g.apply(width, axis=1)
    g["diff_fan"] = np.where(g.maj == "a", g.w, np.where(g.maj == "b", -g.w, 0))
    fan_card = g.groupby(level=0)["diff_fan"].sum()
    fan_rounds_n = g.groupby(level=0).size()
    fan_winner = np.sign(fan_card)   # +1 = a(심판 승자), -1 = b, 0 = 무승부
    # 라운드 수 일치 경기만 비교
    df = pd.DataFrame({"kind": kind, "complete": complete, "n_rounds": n_rounds_judged})
    df["fan_rounds"] = fan_rounds_n.reindex(df.index)
    df["fan_card"] = fan_card.reindex(df.index)
    df["fan_winner"] = fan_winner.reindex(df.index)
    df = df[df.complete & (df.fan_rounds == df.n_rounds)]
    df = df.join(meta)
    # 라운드별 팬 다수 ≠ 심판 다수 라운드 수
    jr = L3.groupby(["fight_id", "round"])["diff_raw"].agg(lambda s: np.sign(np.sign(s).sum()))
    jr.index = jr.index.set_names(["decision_id", "round"])
    gg = g.join(jr.rename("j_maj"), how="inner")
    gg["fan_sign"] = np.where(gg.maj == "a", 1, np.where(gg.maj == "b", -1, 0))
    gg["disagree"] = (gg.fan_sign != gg.j_maj).astype(int)
    rd = gg.groupby(level=0)["disagree"].sum()
    df["rounds_disagree"] = rd.reindex(df.index)

    L = []; o = L.append
    o("# 심판 만장일치 경기에서 팬 스코어카드는 어느 쪽을 가리켰나")
    o(""); o(f"생성: `30_분석/팬_vs_만장일치.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음.")
    o("")
    o("팬 판정 = 라운드마다 팬 다수가 고른 선수에게 그 다수 점수(10-9/10-8)를 주고 합산한 **라운드 다수결 카드**. 개별 팬 카드의 다수결이 아니므로 근사다. 팬 데이터는 공식 결과가 나온 뒤 제출된다(§13-C 앵커링 한계).")
    o(f"대상: 3인 완비 라운드가 경기 전 라운드인 경기 중 팬 라운드 수가 심판 라운드 수와 같은 경기 **{len(df):,}**. 선수명 매핑 실패 팬 행 {unmapped:,}.")
    o("")
    o("## 1. 판정 유형별 — 팬 카드 승자가 심판 승자와 다른 경기")
    o(""); o("| 판정 유형 | 경기 | 팬 카드 승자 = 심판 승자 | 팬 카드 반대 | 팬 카드 무승부 | 반대 비율 |")
    o("|---|---:|---:|---:|---:|---:|")
    for k in ["만장일치", "스플릿", "머저리티"]:
        s = df[df.kind == k]
        if len(s) == 0: continue
        same = int((s.fan_winner > 0).sum()); opp = int((s.fan_winner < 0).sum()); tie = int((s.fan_winner == 0).sum())
        o(f"| {k} | {len(s):,} | {same:,} | **{opp:,}** | {tie:,} | {100 * opp / len(s):.1f}% |")
    o("")
    u = df[df.kind == "만장일치"]
    o("## 2. 만장일치 경기 안에서 — 팬이 심판과 다르게 본 라운드 수")
    o(""); o("| 팬 다수 ≠ 심판 다수인 라운드 수 | 경기 | 비율 |"); o("|---|---:|---:|")
    for k_, v in u.rounds_disagree.value_counts().sort_index().items():
        o(f"| {int(k_)} | {v:,} | {100 * v / len(u):.1f}% |")
    o("")
    o(f"- 만장일치 경기 {len(u):,} 중 팬이 **한 라운드라도** 다르게 본 경기 {int((u.rounds_disagree > 0).sum()):,} ({100 * (u.rounds_disagree > 0).mean():.1f}%)")
    o(f"- 팬 카드 승자가 **뒤집힌** 경기 {int((u.fan_winner < 0).sum()):,} ({100 * (u.fan_winner < 0).mean():.2f}%), 무승부 {int((u.fan_winner == 0).sum()):,}")
    o("")
    opp = u[u.fan_winner < 0].sort_values("fan_card")
    o(f"## 3. 뒤집힌 경기 목록 ({len(opp)}건, 팬 카드 점수차가 큰 순)")
    o(""); o("| 날짜 | 이벤트 | 심판 승자 | 패자 | 라운드 | 팬 카드 (승자 기준 점수차) | 팬이 다르게 본 라운드 |"); o("|---|---|---|---|---:|---:|---:|")
    for fid, r in opp.iterrows():
        o(f"| {pd.Timestamp(r.date):%Y-%m-%d} | {r.event_name} | {r.winner} | {r.loser} | {int(r.n_rounds)} | {int(r.fan_card):+d} | {int(r.rounds_disagree)} |")
    o("")
    # ── 매체 (경기 합계, 라이브 제출이라 팬보다 앵커링이 약함) ──
    ms = pd.concat([pd.read_csv(Path(d) / "media_scores.csv") for d in a.data], ignore_index=True).drop_duplicates()
    ms["decision_id"] = ms.decision_id.astype(str); ms["winner"] = ms.winner.astype(str).str.strip()
    ms = ms[ms.decision_id.isin(df.index)]
    ms["side"] = np.where(ms.winner == ms.decision_id.map(fa), "a", np.where(ms.winner == ms.decision_id.map(fb), "b",
                 np.where(ms.winner.str.lower().isin(["draw", "even"]), "draw", "기타")))
    mm = ms[ms.side.isin(["a", "b", "draw"])].groupby(["decision_id", "side"]).size().unstack(fill_value=0)
    for c in ("a", "b", "draw"):
        if c not in mm.columns: mm[c] = 0
    mm["n"] = mm[["a", "b", "draw"]].sum(axis=1)
    mm = mm[mm.n >= 5]
    mm["media_maj"] = np.where(mm.a > mm.b, "심판 승자", np.where(mm.b > mm.a, "반대", "동수"))
    mm["media_unan"] = (mm.b == 0) & (mm.draw == 0)
    dm = df.join(mm[["n", "a", "b", "media_maj", "media_unan"]], how="inner")
    o("## 4. 같은 질문을 매체 스코어카드로 (경기 합계, 매체 5곳 이상)")
    o("")
    o("매체는 경기 중 실시간으로 채점해 올리는 경우가 많아 팬보다 앵커링이 약하다(확인된 사실은 아니고 §16-5 의 가정). 경기 합계만 있어 라운드 비교는 불가.")
    o(""); o("| 판정 유형 | 경기 | 매체 다수 = 심판 승자 | 매체 다수 반대 | 동수 | 반대 비율 | 매체도 만장일치(심판 승자) |")
    o("|---|---:|---:|---:|---:|---:|---:|")
    for k in ["만장일치", "스플릿", "머저리티"]:
        s_ = dm[dm.kind == k]
        if len(s_) == 0: continue
        o(f"| {k} | {len(s_):,} | {int((s_.media_maj == '심판 승자').sum()):,} | **{int((s_.media_maj == '반대').sum()):,}** | {int((s_.media_maj == '동수').sum()):,} | {100 * (s_.media_maj == '반대').mean():.1f}% | {100 * s_.media_unan.mean():.1f}% |")
    o("")
    um = dm[dm.kind == "만장일치"]
    both = um[(um.media_maj == "반대") & (um.fan_winner < 0)]
    o(f"- 심판 만장일치 {len(um):,} 중 **팬 카드와 매체 다수가 둘 다 반대**: {len(both)} ({100 * len(both) / len(um):.1f}%). 매체만 반대 {int(((um.media_maj == '반대') & ~(um.fan_winner < 0)).sum())}, 팬만 반대 {int(((um.media_maj != '반대') & (um.fan_winner < 0)).sum())}")
    o(f"- 심판 만장일치이면서 매체도 전원 심판 승자: {int(um.media_unan.sum()):,} ({100 * um.media_unan.mean():.1f}%) — '모두가 동의한' 경기의 크기")
    o("")
    o("| 날짜 | 심판 승자 | 패자 | 매체 (승자:패자) | 팬 카드 |"); o("|---|---|---|---:|---:|")
    for fid, r in both.sort_values("date").iterrows():
        o(f"| {pd.Timestamp(r.date):%Y-%m-%d} | {r.winner} | {r.loser} | {int(r.a)}:{int(r.b)} | {int(r.fan_card):+d} |")
    o("")
    # 경기 단위 플래그 저장 (후속 진단용)
    flags = dm[["kind", "n_rounds", "fan_winner", "fan_card", "rounds_disagree", "media_maj", "a", "b", "n"]].rename(
        columns={"a": "media_for_winner", "b": "media_for_loser", "n": "media_n"})
    flags["fan_opp"] = (flags.fan_winner < 0).astype(int)
    flags["media_opp"] = (flags.media_maj == "반대").astype(int)
    flags["both_opp"] = flags.fan_opp * flags.media_opp
    out_csv = Path("30_분석/출력/외부판정_경기.csv")
    flags.to_csv(out_csv, index_label="fight_id", encoding="utf-8-sig")
    o(f"경기 단위 플래그 저장: `{out_csv}` ({len(flags):,}경기)")
    o("")
    o("## 5. 해석 주의")
    o("")
    o("- 팬은 공식 결과를 본 뒤 제출하므로 심판과 **같은 쪽**으로 쏠리는 경향이 있다(앵커링). 그럼에도 반대편을 가리킨 경기는 '팬이 보기에도 논쟁적이었던' 경기의 하한으로 읽을 수 있다.")
    o("- 라운드 다수결 카드는 개별 팬 카드의 다수결과 다를 수 있다. 팬 라운드 pct 가 51:49 인 라운드도 한쪽으로 몰아 센다. `margin` 이 작은 라운드가 많은 경기는 결과가 불안정하다.")
    o("- 이 수치는 참값이 아니다. 심판 만장일치 ≠ 정답, 팬 반대 ≠ 오판정. 불안정성의 또 다른 관측일 뿐이다.")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:40]))
    print(f"... 보고서: {a.report}")


if __name__ == "__main__":
    main()
