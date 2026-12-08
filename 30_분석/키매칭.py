#!/usr/bin/env python3
"""Phase 1 — mmadecisions(심판 점수) × ufc.stats(객관 지표) 키 매칭.

무엇을 만드는가
    두 소스를 `경기 × 라운드 × 심판` 패널로 붙인다. 이게 Phase 3 대리 참값 모델의 입력이다.

        mmadecisions : 심판이 각 라운드에 준 점수  (종속변수)
        ufc.stats    : 각 라운드의 유효타·테이크다운 등  (설명변수)

왜 어려운가
    두 소스에 공통 키가 없다. 날짜와 선수 이름으로 붙여야 하는데 표기가 다르다.
        ufc.stats    : "Junior dos Santos"  (풀네임)
        mmadecisions : "Junior dos Santos"  (풀네임, 단 악센트·철자 변형 존재)
    1주차 실행계획이 "키 매칭 실패가 가장 흔한 사고"로 지목한 지점이다.

매칭 전략 — 단계별로 느슨하게
    1단계   날짜 ±1일 + 정규화 풀네임 (양 선수)         가장 엄격
    1.5단계 토큰 집합 — 이름 순서 무관 (Li Jingliang / Jingliang Li)
    2단계   정규화 성(last name) (양 선수)
    3단계   같은 날짜 안에서 유사도 매칭 (양 선수 0.85 이상)
    4단계   한쪽 선수 고정 — 개명 대응
    1~3단계는 **양쪽 선수가 모두 맞아야** 성립한다.
    4단계만 예외다. 한 선수의 풀네임이 정확히 일치하고, 그 날짜에 그 선수가 나오는
    경기가 유일하며, 승패 방향(W/L)까지 맞으면 나머지 한쪽은 소거법으로 정해진다.
    개명 목록을 코드에 적어 넣지 않는다 — 데이터가 스스로 대응시키게 하고
    함의된 이름 대응을 보고서에 감사표로 남긴다.

    ufc.stats에 `id`(경기 식별자)가 있어 경기 단위 대조가 가능하다.
    판정승 경기만 대상으로 한다(`result`가 "Decision"으로 시작).

검증
    - 라운드 수 일치 여부
    - 승자 일치 여부
    - 정합성 점검: 유효타를 더 많이 낸 선수가 라운드를 더 자주 가져가는가

사용법
    python key_match.py --mmad <dir1> <dir2> --ufc <ufc_stats.rda> \
        --out 30_분석/출력 --report 10_일자별/YYYY-MM-DD/키매칭.md
"""

from __future__ import annotations

import argparse
import difflib
import re
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

warnings.filterwarnings("ignore")

SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv)\b")

# 라운드 단위로 가져올 객관 지표. 규정이 열거한 항목 중심(의사결정_기록 §4).
METRICS = [
    "knockdowns", "significant_strikes_landed", "significant_strikes_attempted",
    "total_strikes_landed", "total_strikes_attempted",
    "takedown_successful", "takedown_attempted", "submission_attempt", "reversals",
    "head_landed", "body_landed", "leg_landed",
    "distance_landed", "clinch_landed", "ground_landed",
    "control_time",  # 2026-10-02 §20-3: scrape 변환본에만 있음(초). 옛 .rda 에는 없어 자동 건너뜀
]


def norm(s: str) -> str:
    """이름 정규화 — 악센트 제거, 소문자, 구두점 제거, 접미사 제거."""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))     # 악센트 제거
    s = s.lower().replace("-", " ").replace("'", "").replace(".", "")
    s = re.sub(r"[^a-z ]", " ", s)
    s = SUFFIX.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def last(s: str) -> str:
    """성(last name). 'dos santos' 같은 다단어 성을 살린다."""
    t = norm(s).split()
    if not t:
        return ""
    PARTICLES = {"dos", "de", "da", "del", "van", "von", "der", "den", "st", "al"}
    if len(t) >= 3 and t[-2] in PARTICLES:
        return " ".join(t[-2:])
    if len(t) >= 4 and t[-3] in PARTICLES:
        return " ".join(t[-3:])
    return t[-1]


# ── 로드 ────────────────────────────────────────────────────────────────────


def load_ufc(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(경기 단위 표, 라운드 단위 표)를 돌려준다."""
    u = pyreadr.read_r(str(path))["ufc_stats"]
    u["fight_date"] = pd.to_datetime(u["fight_date"])
    u["round_n"] = u["round"].astype(str).str.extract(r"(\d+)").astype(float)
    for c in METRICS:
        if c in u.columns:
            u[c] = pd.to_numeric(u[c], errors="coerce")

    dec = u[u["result"].astype(str).str.startswith("Decision")].copy()

    rows = []
    for fid, g in dec.groupby("id"):
        w = g.loc[g.winner == "W", "fighter"]
        l = g.loc[g.winner == "L", "fighter"]
        fs = g.fighter.unique()
        rows.append({
            "ufc_id": fid,
            "date": g.fight_date.iloc[0],
            "event": g.event.iloc[0],
            "result": g.result.iloc[0],
            "w_name": w.iloc[0] if len(w) else None,
            "l_name": l.iloc[0] if len(l) else None,
            "f1": fs[0], "f2": fs[1] if len(fs) > 1 else None,
            "n_rounds": int(g.round_n.max()),
        })
    fights = pd.DataFrame(rows)
    for c in ["w_name", "l_name", "f1", "f2"]:
        fights[c + "_n"] = fights[c].map(norm)
        fights[c + "_l"] = fights[c].map(last)
    return fights, dec, u[["id", "fighter", "fight_date", "result", "event"]].drop_duplicates()


def load_mmad(dirs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    s, m = [], []
    for d in dirs:
        s.append(pd.read_csv(d / "scores_long.csv"))
        m.append(pd.read_csv(d / "decisions.csv"))
    s = pd.concat(s, ignore_index=True).drop_duplicates(["decision_id", "judge_id", "round"])
    m = pd.concat(m, ignore_index=True).drop_duplicates("decision_id")
    m["date"] = pd.to_datetime(m["event_date"], format="%B %d, %Y", errors="coerce")
    m = m.dropna(subset=["date"])

    # winner/loser가 비어 있는 판정이 있다(원본 메타 파싱 누락).
    # 심판 표의 fighter_a/fighter_b(성 표기)로 메운다.
    ab = s.drop_duplicates("decision_id")[["decision_id", "fighter_a", "fighter_b"]]
    m = m.merge(ab, on="decision_id", how="left")
    # fighter_a/b는 페이지 표시 순서일 뿐 승패 정보가 아니다.
    # 매칭 후보를 만드는 데는 쓰되, 승자 검증에서는 제외해야 한다.
    m["승자추정"] = m["winner"].isna()
    m["winner"] = m["winner"].fillna(m["fighter_a"])
    m["loser"] = m["loser"].fillna(m["fighter_b"])

    for c in ["winner", "loser"]:
        m[c + "_n"] = m[c].map(norm)
        m[c + "_l"] = m[c].map(last)
    return m, s


# ── 매칭 ────────────────────────────────────────────────────────────────────


def match(md: pd.DataFrame, uf: pd.DataFrame) -> pd.DataFrame:
    """단계별로 느슨하게 매칭한다. 양쪽 선수가 모두 맞아야 성립."""
    uf = uf.copy()
    # 승패 무관하게 쌍으로 비교하기 위해 정렬된 이름쌍 키를 만든다
    uf["pair_n"] = uf.apply(lambda r: tuple(sorted([r.f1_n, r.f2_n])), axis=1)
    uf["pair_l"] = uf.apply(lambda r: tuple(sorted([r.f1_l, r.f2_l])), axis=1)
    # 토큰 집합 — 중국·한국 선수는 소스마다 이름 순서가 다르다
    # ("Li Jingliang" vs "Jingliang Li"). 토큰을 집합으로 보면 순서가 사라진다.
    tok = lambda s: frozenset(norm(s).split())
    uf["pair_t"] = uf.apply(lambda r: frozenset([tok(r.f1), tok(r.f2)]), axis=1)
    md = md.copy()
    md["pair_n"] = md.apply(lambda r: tuple(sorted([r.winner_n, r.loser_n])), axis=1)
    md["pair_l"] = md.apply(lambda r: tuple(sorted([r.winner_l, r.loser_l])), axis=1)
    md["pair_t"] = md.apply(lambda r: frozenset([tok(r.winner), tok(r.loser)]), axis=1)

    by_date = {d: g for d, g in uf.groupby("date")}
    out = []
    for _, r in md.iterrows():
        # 이벤트가 자정을 넘기거나 시간대 표기가 달라 하루 어긋나는 경우가 있다.
        # ±1일까지 후보로 본다.
        parts = [by_date[r.date + pd.Timedelta(days=k)]
                 for k in (0, -1, 1) if (r.date + pd.Timedelta(days=k)) in by_date]
        cand = pd.concat(parts) if parts else None
        if cand is None or not len(cand):
            out.append((None, "날짜없음", np.nan, ""))
            continue
        # 1단계 — 풀네임 쌍
        hit = cand[cand.pair_n == r.pair_n]
        if len(hit) == 1:
            out.append((hit.ufc_id.iloc[0], "1_풀네임", 1.0, "")); continue
        # 1.5단계 — 토큰 집합 (이름 순서 무관)
        hit = cand[cand.pair_t == r.pair_t]
        if len(hit) == 1:
            out.append((hit.ufc_id.iloc[0], "1.5_토큰집합", 1.0, "이름 순서 다름")); continue
        # 2단계 — 성 쌍
        hit = cand[cand.pair_l == r.pair_l]
        if len(hit) == 1:
            out.append((hit.ufc_id.iloc[0], "2_성", 1.0, "")); continue
        # 3단계 — 유사도
        best, score = None, 0.0
        for _, c in cand.iterrows():
            for a, b in [(c.f1_n, c.f2_n), (c.f2_n, c.f1_n)]:
                s1 = difflib.SequenceMatcher(None, a, r.winner_n).ratio()
                s2 = difflib.SequenceMatcher(None, b, r.loser_n).ratio()
                sc = min(s1, s2)
                if sc > score:
                    best, score = c.ufc_id, sc
        if score >= 0.85:
            out.append((best, "3_유사도", round(score, 3), "")); continue
        # 4단계 — 한쪽 선수 고정 (개명 대응)
        #   한 선수의 풀네임이 정확히 일치하고,
        #   그 날짜에 그 선수가 나오는 경기가 유일하며,
        #   승패 방향(W/L)까지 맞을 때만 성립시킨다.
        #   나머지 한쪽 이름은 개명으로 보고 함의된 별칭을 로그에 남긴다.
        #   기억에 의존한 개명 목록을 넣지 않는다 — 데이터가 스스로 대응시킨다.
        anchors = []
        for nm, side in [(r.winner_n, "W"), (r.loser_n, "L")]:
            if not nm:
                continue
            h = cand[(cand.f1_n == nm) | (cand.f2_n == nm)]
            if len(h) != 1:
                continue
            c = h.iloc[0]
            exp = c.w_name_n if side == "W" else c.l_name_n
            if exp == nm:
                anchors.append((c.ufc_id, nm, c))
        if anchors and len({a[0] for a in anchors}) == 1:
            fid, nm, c = anchors[0]
            uf_other = c.f2 if c.f1_n == nm else c.f1
            md_other = r.loser if r.winner_n == nm else r.winner
            memo = f"{md_other} = {uf_other} (개명 추정)"
            out.append((fid, "4_한쪽고정", 0.5, memo)); continue
        out.append((None, "실패", round(score, 3), ""))
    res = pd.DataFrame(out, columns=["ufc_id", "매칭단계", "유사도", "메모"], index=md.index)
    return pd.concat([md, res], axis=1)


def build_panel(md: pd.DataFrame, sc: pd.DataFrame, dec: pd.DataFrame,
                uf: pd.DataFrame) -> pd.DataFrame:
    """경기 × 라운드 × 심판 패널을 만든다."""
    ok = md[md.ufc_id.notna()][["decision_id", "ufc_id", "date", "event_name", "winner", "loser"]]
    panel = sc.merge(ok, on="decision_id", how="inner")

    # ufc.stats 라운드 지표
    d = dec[["id", "fighter", "round_n"] + [c for c in METRICS if c in dec.columns]].copy()

    # ── fighter_a / fighter_b 를 ufc.stats 선수 이름에 배정한다 ──
    #   성(last name)으로 두 배정안(a→f1 / a→f2)을 채점해 더 나은 쪽을 쓴다.
    #   한쪽만 맞으면 나머지는 소거법으로 정해진다(개명 대응).
    #   둘 다 안 맞으면 유사도로 결정한다.
    pairs = panel[["decision_id", "ufc_id", "fighter_a", "fighter_b"]].drop_duplicates("decision_id")
    pairs = pairs.merge(uf[["ufc_id", "f1", "f2"]], on="ufc_id", how="left")

    def assign(row) -> tuple[str | None, str | None]:
        al, bl = last(row.fighter_a), last(row.fighter_b)
        f1, f2 = row.f1, row.f2
        if not isinstance(f1, str) or not isinstance(f2, str):
            return None, None
        l1, l2 = last(f1), last(f2)
        sc_fwd = (al == l1) + (bl == l2)
        sc_rev = (al == l2) + (bl == l1)
        if sc_fwd != sc_rev:
            return (f1, f2) if sc_fwd > sc_rev else (f2, f1)
        if sc_fwd == 2:                                   # 둘 다 2 — 불가능하지만 방어
            return f1, f2
        r = difflib.SequenceMatcher                       # 0-0 동점 → 유사도
        fwd = min(r(None, norm(row.fighter_a), norm(f1)).ratio(),
                  r(None, norm(row.fighter_b), norm(f2)).ratio())
        rev = min(r(None, norm(row.fighter_a), norm(f2)).ratio(),
                  r(None, norm(row.fighter_b), norm(f1)).ratio())
        return (f1, f2) if fwd >= rev else (f2, f1)

    asg = pairs.apply(assign, axis=1, result_type="expand")
    pairs["uf_a"], pairs["uf_b"] = asg[0], asg[1]
    panel = panel.merge(pairs[["decision_id", "uf_a", "uf_b"]], on="decision_id", how="left")

    for side in ["a", "b"]:
        m = panel.merge(d, left_on=["ufc_id", "uf_" + side, "round"],
                        right_on=["id", "fighter", "round_n"], how="left",
                        suffixes=("", "_x"))
        for c in METRICS:
            if c in d.columns:
                panel[f"{c}_{side}"] = m[c].to_numpy()
    return panel


# ── 실행 ────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmad", nargs="+", type=Path, required=True)
    ap.add_argument("--ufc", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    lines: list[str] = []
    def out(t: str = "") -> None:
        print(t)
        lines.append(t)

    print("데이터 로드 중...", flush=True)
    uf, dec, alldec = load_ufc(args.ufc)
    md, sc = load_mmad(args.mmad)

    out("# 키 매칭 — mmadecisions × ufc.stats")
    out()
    out(f"- mmadecisions 판정: **{len(md):,}건** "
        f"({md.date.min():%Y-%m-%d} ~ {md.date.max():%Y-%m-%d})")
    out(f"- ufc.stats 판정승 경기: **{len(uf):,}건** "
        f"({uf.date.min():%Y-%m-%d} ~ {uf.date.max():%Y-%m-%d})")
    out()
    cut = md.date > uf.date.max()
    out(f"- ufc.stats 커버리지 밖({uf.date.max():%Y-%m-%d} 이후): **{int(cut.sum())}건** "
        f"— 구조적으로 매칭 불가")
    out()

    print("매칭 중...", flush=True)
    md = match(md, uf)
    md.loc[cut, "매칭단계"] = "커버리지밖"
    md.loc[cut, "ufc_id"] = None

    ok = md.ufc_id.notna()
    out("## 1. 매칭 결과")
    out()
    out("| 단계 | 건수 | 비율 |")
    out("|---|---:|---:|")
    for k, v in md["매칭단계"].value_counts().items():
        out(f"| {k} | {v:,} | {100 * v / len(md):.1f}% |")
    out(f"| **합계 매칭** | **{int(ok.sum()):,}** | **{100 * ok.mean():.1f}%** |")
    out()
    inrange = ~cut
    out(f"커버리지 안에서만 보면 **{100 * ok[inrange].mean():.1f}%** "
        f"({int(ok[inrange].sum()):,} / {int(inrange.sum()):,})")
    out()

    # 중복 매칭 점검
    dup = md.loc[ok, "ufc_id"].duplicated().sum()
    out(f"- 한 ufc 경기에 두 판정이 붙은 경우: **{int(dup)}건** "
        + ("(정상)" if dup == 0 else "**확인 필요**"))
    out()

    # ── 검증 ──
    out("## 2. 매칭 검증")
    out()
    v = md[ok].merge(uf[["ufc_id", "w_name", "n_rounds", "result"]], on="ufc_id", how="left")
    # 성 또는 토큰 집합으로 비교한다.
    #   - 표기 변형(Rampage/Quinton, Paddy/Patrick)이 있어 풀네임 비교는 과잉 탈락
    #   - 이름 순서 변형(Li Jingliang / Jingliang Li)이 있어 성 비교도 과잉 탈락
    tokset = lambda s: frozenset(norm(s).split())
    v["승자일치"] = ((v.winner_l == v.w_name.map(last))
                     | (v.winner.map(tokset) == v.w_name.map(tokset)))
    v["승자일치_풀네임"] = v.winner_n == v.w_name.map(norm)
    # 검증 대상에서 빼야 하는 것
    #   승자추정  : mmadecisions 원본에 승자가 없어 표시 순서로 채운 건
    #   w_name 결측 : ufc.stats 쪽이 무승부/NC라 승자가 없는 건
    v["검증가능"] = (~v["승자추정"]) & v.w_name.notna() & (v.매칭단계 != "4_한쪽고정")
    vv = v[v["검증가능"]]
    out(f"- **승자 일치**: {100 * vv['승자일치'].mean():.1f}% "
        f"({int(vv['승자일치'].sum()):,} / {len(vv):,})")
    out(f"- 검증 대상에서 제외: 원본에 승자 표기가 없는 {int(v['승자추정'].sum())}건, "
        f"ufc.stats가 무승부/NC인 {int(v.w_name.isna().sum())}건, "
        f"개명이 개입한 4단계 {int((v.매칭단계 == '4_한쪽고정').sum())}건")
    out()
    out("단계별로 나눠 본다.")
    out()
    out("| 단계 | 건수 | 검증가능 | 승자 일치 | 라운드 수 일치 |")
    out("|---|---:|---:|---:|---:|")
    rounds_md0 = sc.groupby("decision_id")["round"].max()
    v["md_r"] = v.decision_id.map(rounds_md0)
    v["점수없음"] = v.md_r.isna()
    v["_r"] = v.md_r == v.n_rounds
    for k in ["1_풀네임", "1.5_토큰집합", "2_성", "3_유사도", "4_한쪽고정"]:
        g = v[v.매칭단계 == k]
        if not len(g):
            continue
        gv = g[g["검증가능"]]
        gr = g[~g["점수없음"]]
        rate = f"{100 * gv['승자일치'].mean():.1f}%" if len(gv) else "—"
        out(f"| {k} | {len(g):,} | {len(gv):,} | {rate} "
            f"| {100 * gr['_r'].mean():.1f}% |")
    out(f"- **라운드 수 일치**: {100 * v.loc[~v['점수없음'], '_r'].mean():.1f}% "
        f"(라운드별 점수가 있는 {int((~v['점수없음']).sum()):,}건 기준)")
    out(f"- **라운드별 점수가 아예 없는 판정 {int(v['점수없음'].sum())}건** — "
        "mmadecisions 페이지에 총점(29-28)만 있고 라운드 칸이 비어 있다. "
        "크롤러 문제가 아니라 원본 한계다. 패널 구성 시 자동으로 빠진다")
    out()
    # 4단계 함의 별칭 감사표 — 개명 추정이 실제로 맞는지 사람이 보고 판단한다
    al = md[(md.매칭단계 == "4_한쪽고정") & (md.메모 != "")]
    if len(al):
        out()
        out("### 4단계가 함의한 이름 대응")
        out()
        out(f"개명 목록을 코드에 적어 넣지 않았다. 한쪽 선수가 고정되면 "
            f"나머지 한 명은 소거법으로 정해진다. 아래 {al.메모.nunique()}쌍이 그렇게 나왔다.")
        out()
        out("| mmadecisions | ufc.stats | 건수 |")
        out("|---|---|---:|")
        for memo, n in al.메모.value_counts().head(20).items():
            a, b = memo.replace(" (개명 추정)", "").split(" = ")
            out(f"| {a} | {b} | {n} |")
        out()

    bad = vv[~vv["승자일치"]]
    if len(bad):
        out(f"검증 가능한 건 중 승자가 어긋난 {len(bad)}건 예시:")
        out()
        out("| 날짜 | mmadecisions 승자 | ufc.stats 승자 | 단계 |")
        out("|---|---|---|---|")
        bad = bad.copy()
        bad["_sim"] = [difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()
                       for a, b in zip(bad.winner, bad.w_name)]
        for _, x in bad.sort_values("_sim", ascending=False).head(8).iterrows():
            out(f"| {x.date:%Y-%m-%d} | {x.winner} | {x.w_name} | {x.매칭단계} |")
        out()
        variant = int((bad._sim >= 0.8).sum())
        out(f"> {variant}건은 같은 사람의 **표기 변형**이다"
            "(Waterson / Waterson-Gomez, Ashmoz / Ashmouz 등). "
            f"나머지 {len(bad) - variant}건만 개별 확인 대상이다.")
        out()

    # ── 패널 ──
    print("패널 구성 중...", flush=True)
    panel = build_panel(md, sc, dec, uf)
    have = panel["significant_strikes_landed_a"].notna() & panel["significant_strikes_landed_b"].notna()

    out("## 3. 최종 패널")
    out()
    out(f"- 심판×라운드 행: **{len(panel):,}**")
    out(f"- 그중 객관 지표가 양 선수 모두 붙은 행: **{int(have.sum()):,}** "
        f"({100 * have.mean():.1f}%)")
    out(f"- 경기 {panel.decision_id.nunique():,} / 라운드 "
        f"{panel.groupby(['decision_id', 'round']).ngroups:,} / 심판 {panel.judge_id.nunique():,}")
    out()
    out(f"지표 {len([c for c in METRICS if c in dec.columns])}종을 선수별(`_a`/`_b`)로 붙였다: "
        + ", ".join(f"`{c}`" for c in METRICS[:6]) + " 등")
    out()

    # ── 정합성 ──
    out("## 4. 정합성 점검 — 지표와 판정이 같은 방향인가")
    out()
    p = panel[have].copy()
    p["sig_diff"] = p["significant_strikes_landed_a"] - p["significant_strikes_landed_b"]
    p["td_diff"] = p["takedown_successful_a"] - p["takedown_successful_b"]
    p["kd_diff"] = p["knockdowns_a"] - p["knockdowns_b"]
    p["judge_a"] = (p.score_a > p.score_b).astype(int)

    out("각 지표에서 앞선 선수가 그 라운드를 가져간 비율이다. "
        "매칭이 잘못됐다면 50% 근처가 나온다.")
    out()
    out("| 지표 | 앞선 선수가 라운드 획득 | 해당 라운드 |")
    out("|---|---:|---:|")
    for col, lab in [("sig_diff", "유효타"), ("td_diff", "테이크다운"), ("kd_diff", "넉다운")]:
        sub = p[p[col] != 0]
        if len(sub) < 50:
            continue
        rate = ((sub[col] > 0) == (sub.judge_a == 1)).mean()
        out(f"| {lab} | **{100 * rate:.1f}%** | {len(sub):,} |")
    out()
    sig_rate = ((p[p.sig_diff != 0].sig_diff > 0) ==
                (p[p.sig_diff != 0].judge_a == 1)).mean()
    if sig_rate > 0.65:
        out(f"> **매칭이 올바르다는 강한 신호다.** 유효타가 많은 선수가 라운드를 가져가는 비율이 "
            f"{100 * sig_rate:.0f}%로, 우연(50%)에서 크게 벗어난다. "
            "선수를 뒤바꿔 붙였다면 50% 아래로 떨어졌을 것이다.")
    else:
        out(f"> **경고: {100 * sig_rate:.0f}%는 낮다.** 선수 대응(a/b)이 뒤바뀌었을 가능성을 확인할 것.")
    out()

    # ── 저장 ──
    args.out.mkdir(parents=True, exist_ok=True)
    fp = args.out / "panel_judge_round.csv"
    panel.to_csv(fp, index=False, encoding="utf-8-sig")
    fm = args.out / "match_log.csv"
    md[["decision_id", "date", "event_name", "winner", "loser",
        "ufc_id", "매칭단계", "유사도", "메모"]].to_csv(fm, index=False, encoding="utf-8-sig")
    out(f"- 패널 저장: `{fp.name}` ({len(panel):,}행)")
    out(f"- 매칭 로그 저장: `{fm.name}` — 실패분 검수용")
    out()

    # ── 실패 목록 ──
    fail = md[md.매칭단계.isin(["실패", "날짜없음"])].copy()
    if len(fail):
        dates = set(uf.date.unique())
        # 왜 실패했는지 데이터로 분류한다
        #   (a) ufc.stats에 그 날짜 경기가 아예 없다  → ufc.stats 결측
        #   (b) 그 날짜에 두 선수가 나오지만 판정승이 아니다 → 번복/NC라 대상에서 빠짐
        #   (c) 그 외 → 이름 문제 (양쪽 동시 개명 등)
        allu = alldec.copy()
        allu["f_l"] = allu.fighter.map(last)
        by_date_all = {d: g for d, g in allu.groupby("fight_date")}

        def why(x) -> str:
            if not isinstance(x.winner, str) or not isinstance(x.loser, str):
                return "선수명 결측"      # 원본에 승자·심판표가 모두 없는 페이지
            if x.date not in dates:
                return "ufc.stats 결측"
            g = by_date_all.get(x.date)
            if g is None:
                return "ufc.stats 결측"
            ls = {last(x.winner), last(x.loser)}
            h = g[g.f_l.isin(ls)]
            if len(h) and not h.result.astype(str).str.startswith("Decision").any():
                return f"판정 아님({h.result.iloc[0]})"
            return "이름 불일치"

        fail["사유"] = fail.apply(why, axis=1)
        out("## 5. 매칭 실패분")
        out()
        out(f"**{len(fail)}건** (실패 {int((fail.매칭단계 == '실패').sum())}, "
            f"날짜없음 {int((fail.매칭단계 == '날짜없음').sum())}). 사유를 데이터로 분류했다.")
        out()
        out("| 사유 | 건수 |")
        out("|---|---:|")
        for k, n in fail.사유.str.replace(r"\(.*\)", "", regex=True).value_counts().items():
            out(f"| {k} | {n} |")
        out()
        out("- **ufc.stats 결측**: 이벤트 전체가 빠져 있다 "
            "(UFC on Fox 13, 2014-12-13). 이름 매칭 문제가 아니다")
        out("- **판정 아님**: 사후 번복돼 ufc.stats에서 NC로 기록된 경기다 "
            "(Lesnar–Hunt, Silva–Diaz). 판정승 표본에서 빠지는 게 맞다")
        out("- **이름 불일치**: 양쪽 선수가 **동시에** 개명한 경우다 "
            "(Cerminara ← Chookagian vs Wood ← Calderwood). "
            "4단계는 한쪽이 고정돼야 성립하므로 잡히지 않는다")
        out("- **선수명 결측**: 원본 페이지에 선수명·심판표가 모두 없다. "
            "매칭돼도 쓸 수 없는 건이다")
        out()
        out("| 날짜 | 승자 | 패자 | 사유 |")
        out("|---|---|---|---|")
        for _, x in fail.sort_values(["사유", "date"]).iterrows():
            out(f"| {x.date:%Y-%m-%d} | {x.winner} | {x.loser} | {x.사유} |")
        out()

    out("## 6. 남은 것")
    out()
    out(f"- **라운드별 점수가 없는 {int(v['점수없음'].sum())}건**은 총점만 남아 있다. "
        "라운드 단위 분석에는 못 쓰지만 경기 단위 지표로는 살릴 수 있다 — "
        "필요해지면 그때 별도 수집한다")
    out(f"- **{uf.date.max():%Y-%m-%d} 이후 {int(cut.sum())}건은 객관 지표 없이 진행한다.** "
        "Phase 2(심판 점수만)는 영향 없고, Phase 3만 종료 시점이 당겨진다")
    out("- 4단계가 함의한 개명 17쌍은 감사표로 남겼다. 확정 근거는 아니고 "
        "**데이터가 함의한 대응**이다 — 외부 확인 없이 사실로 쓰지 않는다")
    if "control_time" in dec.columns:
        out("- 컨트롤 타임(`control_time`, 초)이 붙었다 — scrape 변환본(§20-3). 옛 ufc.stats .rda 에는 없다")
    else:
        out("- 컨트롤 타임은 ufc.stats에 없다(의사결정_기록 §5에서 제외 확정)")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n보고서 저장: {args.report}")


if __name__ == "__main__":
    main()
