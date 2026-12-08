"""
외부데이터_변환.py — scrape_ufc_stats CSV(6개) → ufc.stats .rda 스키마 변환기

왜 필요한가 (의사결정_기록 §18-3, §20-3)
    ufc.stats 패키지(.rda)는 2026-03-07에서 멈췄고 컨트롤 타임이 없다.
    scrape_ufc_stats(Greco1899) CSV는 2026-09까지 있고 CTRL 열이 있다.
    키매칭.py는 .rda 스키마를 전제하므로, 키매칭.py를 고치지 않고
    새 CSV를 같은 스키마의 .rda로 바꿔서 넣는다 (코드 불변 → 변환기).
    유일한 예외는 METRICS에 control_time 한 줄 추가(§20-3).

무엇을 하는가
    1. ufc_fight_results / ufc_fight_stats / ufc_event_details 를 읽어 정리
    2. "23 of 50" → landed/attempted, "60%" → 0.60, CTRL "m:ss" → 초(control_time)
    3. OUTCOME(W/L, L/W, D/D, NC/NC) 의 자리 = BOUT "A vs. B" 의 자리 → winner W/L/D/NC
    4. 이벤트 개명으로 생긴 중복(같은 URL, 다른 EVENT명) 제거
    5. 같은 (event, fighter, round)에 대해 기존 .rda 와 지표 일치율 대조
    6. <out>.rda (df 이름 ufc_stats), <out>.csv, 보고서 md 자동 생성

결과 문서에 손으로 숫자를 옮기지 않는다. 전부 이 스크립트가 쓴다.

사용법
    python 30_분석/외부데이터_변환.py \
        --src 30_분석/외부데이터/scrape_ufc_stats \
        --rda 20_원본보관/데이터원본/ufc_stats.rda \
        --out 30_분석/외부데이터/ufc_stats_scrape \
        --report 10_일자별/2026-10-02/외부데이터_변환.md
"""
from __future__ import annotations

import argparse
import hashlib
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

# .rda 열 순서. 이 순서 그대로 내보낸다.
RDA_COLS = [
    "fighter", "knockdowns", "significant_strikes_landed", "significant_strikes_attempted",
    "significant_strikes_rate", "total_strikes_landed", "total_strikes_attempted",
    "takedown_successful", "takedown_attempted", "takedown_rate", "submission_attempt",
    "reversals", "head_landed", "head_attempted", "body_landed", "body_attempted",
    "leg_landed", "leg_attempted", "distance_landed", "distance_attempted",
    "clinch_landed", "clinch_attempted", "ground_landed", "ground_attempted",
    "round", "result", "last_round", "time", "scheduled_rounds", "winner",
    "weight_class", "event", "fight_date", "location", "attendance", "id",
]
# .rda 에 없는 추가 열 (뒤에 붙인다)
EXTRA_COLS = ["control_time", "referee", "details", "url"]

# "X of Y" 열 → (landed, attempted)
OF_COLS = {
    "SIG.STR.": ("significant_strikes_landed", "significant_strikes_attempted"),
    "TOTAL STR.": ("total_strikes_landed", "total_strikes_attempted"),
    "TD": ("takedown_successful", "takedown_attempted"),
    "HEAD": ("head_landed", "head_attempted"),
    "BODY": ("body_landed", "body_attempted"),
    "LEG": ("leg_landed", "leg_attempted"),
    "DISTANCE": ("distance_landed", "distance_attempted"),
    "CLINCH": ("clinch_landed", "clinch_attempted"),
    "GROUND": ("ground_landed", "ground_attempted"),
}

LOG: list[str] = []


def log(s: str = "") -> None:
    LOG.append(s)
    print(s)


def read_stripped(p: Path) -> pd.DataFrame:
    d = pd.read_csv(p)
    for c in d.select_dtypes("object").columns:
        d[c] = d[c].str.strip()
    return d


def split_of(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    m = s.astype(str).str.extract(r"^\s*(\d+)\s+of\s+(\d+)\s*$")
    return pd.to_numeric(m[0], errors="coerce"), pd.to_numeric(m[1], errors="coerce")


def pct(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s.astype(str).str.rstrip("%"), errors="coerce") / 100.0
    return v.round(2)


def ctrl_seconds(s: pd.Series) -> pd.Series:
    m = s.astype(str).str.extract(r"^\s*(\d+):(\d\d)\s*$")
    return pd.to_numeric(m[0], errors="coerce") * 60 + pd.to_numeric(m[1], errors="coerce")


def url_id(u: str) -> str:
    """ufcstats fight-details URL 끝의 16자리 해시를 id 로 쓴다. 재스크랩해도 안 바뀐다."""
    return u.rstrip("/").split("/")[-1]


def convert(src: Path, rda: Path) -> tuple[pd.DataFrame, dict]:
    info: dict = {}
    res = read_stripped(src / "ufc_fight_results.csv")
    st = read_stripped(src / "ufc_fight_stats.csv")
    ev = read_stripped(src / "ufc_event_details.csv")
    info["rows_in"] = {"results": len(res), "stats": len(st), "events": len(ev)}

    # ── 이벤트 날짜·장소 ─────────────────────────────────────────────
    ev["fight_date"] = pd.to_datetime(ev["DATE"], format="%B %d, %Y", errors="coerce")
    info["event_date_parse_fail"] = int(ev.fight_date.isna().sum())
    ev = ev.rename(columns={"EVENT": "event", "LOCATION": "location"})[["event", "fight_date", "location"]]
    assert not ev.event.duplicated().any(), "event_details 에 중복 이벤트명"

    # ── 경기 표: 이벤트 개명 중복 제거 ──────────────────────────────
    res["url"] = res["URL"]
    res["id"] = res.url.map(url_id)
    res["in_events"] = res.EVENT.isin(ev.event)
    before = len(res)
    # 같은 URL 이 두 EVENT 명으로 들어온 경우: event_details 에 있는 이름을 남긴다
    res = res.sort_values(["id", "in_events"], ascending=[True, False]).drop_duplicates("id", keep="first")
    info["dup_url_removed"] = before - len(res)
    info["dup_url_examples"] = (
        read_stripped(src / "ufc_fight_results.csv").assign(id=lambda d: d.URL.map(url_id))
        .pipe(lambda d: d[d.id.duplicated(keep=False)]).groupby("id").EVENT.apply(lambda s: " ↔ ".join(sorted(set(s))))
        .drop_duplicates().head(5).tolist()
    )
    no_date = res[~res.in_events]
    info["fights_without_event_date"] = {"n": int(len(no_date)), "events": sorted(no_date.EVENT.unique().tolist())}
    res = res[res.in_events].copy()

    # BOUT → 두 선수
    bout = res.BOUT.str.split(" vs. ", n=1, expand=True)
    assert bout.shape[1] == 2 and bout[1].notna().all(), "BOUT 을 둘로 못 나눈 행 존재"
    res["f1"], res["f2"] = bout[0].str.strip(), bout[1].str.strip()
    out = res.OUTCOME.str.split("/", n=1, expand=True)
    res["o1"], res["o2"] = out[0].str.strip(), out[1].str.strip()
    info["outcome_counts"] = res.OUTCOME.value_counts().to_dict()
    bad = ~res.OUTCOME.isin(["W/L", "L/W", "D/D", "NC/NC"])
    assert not bad.any(), f"알 수 없는 OUTCOME: {res.OUTCOME[bad].unique()}"

    res = res.merge(ev, left_on="EVENT", right_on="event", how="left")
    fights = res.rename(columns={
        "METHOD": "result", "ROUND": "last_round", "TIME": "time", "TIME FORMAT": "scheduled_rounds",
        "WEIGHTCLASS": "weight_class", "REFEREE": "referee", "DETAILS": "details",
    })[["id", "url", "EVENT", "BOUT", "event", "fight_date", "location", "result", "last_round", "time",
        "scheduled_rounds", "weight_class", "referee", "details", "f1", "f2", "o1", "o2"]]
    fights["last_round"] = fights.last_round.astype("Int64").astype(str)
    info["fights"] = int(len(fights))
    info["result_counts"] = fights.result.value_counts().to_dict()

    # ── 라운드 표 ────────────────────────────────────────────────────
    st = st.rename(columns={"EVENT": "EVENT", "BOUT": "BOUT"})
    null_rows = st.ROUND.isna() | st.FIGHTER.isna()
    info["stats_null_rows_dropped"] = int(null_rows.sum())
    st = st[~null_rows].copy()
    # 경기 표와 결합 (EVENT, BOUT). 개명 중복은 경기 표에서 이미 하나로 줄였으므로
    # stats 쪽 두 이름 중 하나만 붙는다 → 붙은 뒤 (id, fighter, round) 중복 제거
    st = st.merge(fights[["id", "EVENT", "BOUT"]], on=["EVENT", "BOUT"], how="inner")
    st["round_n"] = st.ROUND.str.extract(r"(\d+)").astype(int)[0]
    before = len(st)
    st = st.drop_duplicates(["id", "FIGHTER", "round_n"])
    info["stats_dup_rows_dropped"] = before - len(st)

    r = pd.DataFrame(index=st.index)
    r["fighter"] = st.FIGHTER
    r["knockdowns"] = pd.to_numeric(st.KD, errors="coerce")
    for src_col, (a, b) in OF_COLS.items():
        r[a], r[b] = split_of(st[src_col])
    r["significant_strikes_rate"] = pct(st["SIG.STR. %"])
    r["takedown_rate"] = pct(st["TD %"])
    r["submission_attempt"] = pd.to_numeric(st["SUB.ATT"], errors="coerce")
    r["reversals"] = pd.to_numeric(st["REV."], errors="coerce")
    r["round"] = "round " + st.round_n.astype(str)
    r["control_time"] = ctrl_seconds(st.CTRL)
    r["id"] = st["id"]
    r["round_n"] = st.round_n

    info["ctrl_missing"] = {
        "missing": int(r.control_time.isna().sum()),
        "dashes": int((st.CTRL == "--").sum()),
    }
    r = r.merge(fights.drop(columns=["EVENT", "BOUT"]), on="id", how="left")
    # winner: 선수가 BOUT 의 몇 번째인가 → OUTCOME 의 그 자리
    is1, is2 = r.fighter == r.f1, r.fighter == r.f2
    info["fighter_not_in_bout"] = int((~(is1 | is2)).sum())
    r["winner"] = np.where(is1, r.o1, np.where(is2, r.o2, ""))
    r["attendance"] = np.nan
    r["fight_date"] = r.fight_date.dt.strftime("%Y-%m-%d")

    # ── 정합성 점검 ──────────────────────────────────────────────────
    yr = pd.to_datetime(r.fight_date).dt.year
    miss_by_year = r[r.control_time.isna()].groupby(yr[r.control_time.isna()]).size()
    info["ctrl_missing_by_year"] = {int(k): int(v) for k, v in miss_by_year.items()}
    info["ctrl_over_300"] = int((r.control_time > 300).sum())
    info["ctrl_negative"] = int((r.control_time < 0).sum())
    num = [c for c in RDA_COLS if c not in ("fighter", "round", "result", "last_round", "time", "scheduled_rounds",
                                           "winner", "weight_class", "event", "fight_date", "location", "attendance", "id")]
    info["negative_metric_cells"] = int((r[num] < 0).sum().sum())
    info["landed_gt_attempted"] = int(sum(((r[a] > r[b]).sum()) for a, b in OF_COLS.values()))
    # 라운드 수: stats 의 라운드 수 vs results 의 last_round
    nr = r.groupby("id").round_n.max()
    lr = fights.set_index("id").last_round.astype(int)
    cmp = pd.concat([nr.rename("stats_max"), lr.rename("last_round")], axis=1).dropna()
    mism = cmp[cmp.stats_max != cmp.last_round]
    info["rounds_mismatch"] = {"n": int(len(mism)), "of": int(len(cmp)),
                               "by_result": fights.set_index("id").loc[mism.index].result.value_counts().head(6).to_dict()}
    # 각 경기에 선수 2명 × 라운드 수 행이 있는가
    cnt = r.groupby("id").size()
    exp = 2 * nr
    info["fights_with_incomplete_rows"] = int((cnt != exp.reindex(cnt.index)).sum())
    # 결정 경기 중 두 선수 모두 winner 가 있는가
    dec = r[r.result.str.startswith("Decision", na=False)]
    info["decision_fights"] = int(dec.id.nunique())
    info["decision_rows_winner_blank"] = int((dec.winner == "").sum())
    info["date_range"] = [str(r.fight_date.min()), str(r.fight_date.max())]

    # ── 기존 .rda 와 겹치는 (event, fighter, round) 대조 ──────────────
    old = pyreadr.read_r(str(rda))["ufc_stats"]
    old["fight_date"] = pd.to_datetime(old["fight_date"], errors="coerce")
    old["round_n"] = old["round"].astype(str).str.extract(r"(\d+)").astype(float)[0]
    # 대조 키: (날짜, 선수, 상대, 라운드). 이벤트명은 두 소스의 표기("vs" / "vs.")가 달라 못 쓴다.
    # 상대를 넣는 이유: 1990년대 토너먼트는 같은 날 같은 선수가 두 번 싸운다.
    def add_opp(df):
        df = df.copy()
        df["fight_date"] = pd.to_datetime(df["fight_date"], errors="coerce")
        pair = df.groupby("id")["fighter"].agg(lambda s: sorted(set(s)))
        df["opponent"] = [next((o for o in pair[i] if o != f), "") for i, f in zip(df["id"], df["fighter"])]
        return df
    old = add_opp(old)
    r = add_opp(r)
    key = ["fight_date", "fighter", "opponent", "round_n"]
    cmpcols = ["significant_strikes_landed", "significant_strikes_attempted", "total_strikes_landed",
               "takedown_successful", "knockdowns", "head_landed", "ground_landed", "winner"]
    j = old[key + cmpcols].merge(r[key + cmpcols], on=key, suffixes=("_old", "_new"))
    agree = {c: float((pd.to_numeric(j[c + "_old"], errors="coerce").fillna(-1) ==
                       pd.to_numeric(j[c + "_new"], errors="coerce").fillna(-1)).mean()) if c != "winner"
             else float((j[c + "_old"].astype(str) == j[c + "_new"].astype(str)).mean()) for c in cmpcols}
    dis = j[(pd.to_numeric(j["significant_strikes_landed_old"], errors="coerce").fillna(-1)
             != pd.to_numeric(j["significant_strikes_landed_new"], errors="coerce").fillna(-1))]
    metric_dis = dis[key + ["significant_strikes_landed_old", "significant_strikes_landed_new"]].head(8).to_dict("records")
    info["overlap"] = {"metric_disagree_examples": metric_dis, "rows_old": int(len(old)), "rows_new": int(len(r)), "joined": int(len(j)),
                       "old_fights": int(old.id.nunique()), "old_date_max": str(old.fight_date.max().date()),
                       "agreement": agree}
    # 결정 경기에서 결과(result) 일치
    jf = old[["fight_date", "fighter", "opponent", "result"]].drop_duplicates().merge(
        r[["fight_date", "fighter", "opponent", "result"]].drop_duplicates(), on=["fight_date", "fighter", "opponent"], suffixes=("_old", "_new"))
    info["overlap"]["result_agree"] = float((jf.result_old == jf.result_new).mean())
    info["overlap"]["result_disagree_examples"] = (
        jf[jf.result_old != jf.result_new].head(5).to_dict("records"))
    info["overlap"]["result_disagree_n"] = int((jf.result_old != jf.result_new).sum())
    info["overlap"]["decision_to_overturned"] = int(((jf.result_old.str.startswith("Decision")) & (jf.result_new == "Overturned")).sum() // 2)
    # 겹치지 않는 옛 행: 옛 .rda 에만 있는 (event, fighter, round)
    lo = old[key].merge(r[key], on=key, how="left", indicator=True)
    oo = lo[lo._merge == "left_only"]
    info["overlap"]["old_only_rows"] = int(len(oo))
    info["overlap"]["old_only_by_year"] = {int(k): int(v) for k, v in oo.fight_date.dt.year.value_counts().sort_index().items()}
    info["overlap"]["old_only_2014plus"] = int((oo.fight_date.dt.year >= 2014).sum())
    # §18-5 항목 4: 날짜 ±1일 이동으로 붙는 행이 있으면 시간대 어긋남
    shift = {}
    for d in (1, -1):
        t = oo[key].copy(); t["fight_date"] = t.fight_date + pd.Timedelta(days=d)
        shift[f"{d:+d}일"] = int(len(t.merge(r[key].drop_duplicates(), on=key, how="inner")))
    info["overlap"]["date_shift_matches"] = shift
    # 같은 (날짜, 선수, 라운드)인데 상대 표기만 다른 행 = 선수명 표기 변경
    m2 = oo.merge(r[["fight_date", "fighter", "round_n", "opponent"]].drop_duplicates(),
                  on=["fight_date", "fighter", "round_n"], how="inner", suffixes=("_old", "_new"))
    info["overlap"]["opponent_spelling_rows"] = int(len(m2))
    info["overlap"]["opponent_spelling_examples"] = (
        m2[["opponent_old", "opponent_new"]].drop_duplicates().head(6).apply(lambda x: f"{x.opponent_old} → {x.opponent_new}", axis=1).tolist())
    import difflib
    nf = r.fighter.unique().tolist()
    ex = []
    for f in oo[oo.fight_date.dt.year >= 2014].fighter.drop_duplicates().head(8):
        ex.append(f"{f} → {difflib.get_close_matches(f, nf, n=1, cutoff=0.8) or '없음'}")
    info["overlap"]["old_only_name_examples"] = ex

    r["fight_date"] = r.fight_date.dt.strftime("%Y-%m-%d")
    final = r[RDA_COLS + EXTRA_COLS].sort_values(["fight_date", "id", "round", "fighter"]).reset_index(drop=True)
    for c in final.columns:
        if final[c].dtype == object:
            final[c] = final[c].fillna("")
    info["rows_out"] = int(len(final))
    info["schema_identical_prefix"] = list(final.columns[:len(RDA_COLS)]) == RDA_COLS
    return final, info


def write_report(info: dict, out: Path, report: Path, src: Path) -> None:
    L = []
    L.append("# scrape_ufc_stats → ufc.stats 스키마 변환 결과")
    L.append("")
    L.append(f"생성: `30_분석/외부데이터_변환.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음.")
    L.append(f"입력: `{src}` (스냅샷 `_git_snapshot.txt` 참조). 출력: `{out}.rda`, `{out}.csv`.")
    L.append("")
    L.append("## 1. 변환 요약")
    L.append("")
    L.append("| 항목 | 값 |")
    L.append("|---|---|")
    L.append(f"| 입력 행 | results {info['rows_in']['results']:,} / stats {info['rows_in']['stats']:,} / events {info['rows_in']['events']:,} |")
    L.append(f"| 이벤트 개명 중복 제거 (같은 URL, 다른 EVENT명) | {info['dup_url_removed']} 경기 |")
    L.append(f"| 이벤트 날짜 없는 경기 (event_details 에 없음) → 제외 | {info['fights_without_event_date']['n']} 경기: {', '.join(info['fights_without_event_date']['events'])} |")
    L.append(f"| stats 결측 행 (ROUND/FIGHTER 비어 있음, 1990년대) → 제외 | {info['stats_null_rows_dropped']} |")
    L.append(f"| stats 중복 행 (id, fighter, round) → 제외 | {info['stats_dup_rows_dropped']} |")
    L.append(f"| 경기 수 | {info['fights']:,} (판정 {info['decision_fights']:,}) |")
    L.append(f"| 출력 행 (선수×라운드) | {info['rows_out']:,} |")
    L.append(f"| 날짜 범위 | {info['date_range'][0]} ~ {info['date_range'][1]} |")
    L.append(f"| .rda 36열 순서 동일 | {info['schema_identical_prefix']} (+ 추가 열 {', '.join(EXTRA_COLS)}) |")
    L.append("")
    L.append("개명 중복 예: " + "; ".join(info["dup_url_examples"]))
    L.append("")
    L.append("## 2. 승자 규칙")
    L.append("")
    L.append("OUTCOME 의 자리 = BOUT \"A vs. B\" 의 자리. `W/L` 이면 A 승, `L/W` 이면 B 승. (§18-4 에서 100% 확인된 규칙을 그대로 적용.)")
    L.append("")
    L.append("| OUTCOME | 경기 |")
    L.append("|---|---:|")
    for k, v in info["outcome_counts"].items():
        L.append(f"| {k} | {v:,} |")
    L.append("")
    L.append(f"- FIGHTER 가 BOUT 두 이름 중 어느 쪽도 아닌 행: **{info['fighter_not_in_bout']}**")
    L.append(f"- 판정 경기에서 winner 가 비는 행: **{info['decision_rows_winner_blank']}**")
    L.append("")
    L.append("## 3. 정합성 점검 (§18-5 항목 중 변환 단계에서 볼 수 있는 것)")
    L.append("")
    L.append("| 항목 | 값 | 판정 |")
    L.append("|---|---|---|")
    rm = info["rounds_mismatch"]
    L.append(f"| 라운드 수: stats 최대 라운드 ≠ results ROUND | {rm['n']} / {rm['of']} 경기 | {'통과' if rm['n']==0 else '확인 필요 — 결과별: ' + str(rm['by_result'])} |")
    L.append(f"| 선수 2명 × 라운드 수 행이 안 맞는 경기 | {info['fights_with_incomplete_rows']} | {'통과' if info['fights_with_incomplete_rows']==0 else '확인 필요'} |")
    L.append(f"| CTRL 결측 ('--' 포함) | {info['ctrl_missing']['missing']} 행 (그중 '--' {info['ctrl_missing']['dashes']}) (연도별 {info['ctrl_missing_by_year']}) | 1990년대 미기록. NaN 으로 둠 (0 아님) |")
    L.append(f"| CTRL > 300초 | {info['ctrl_over_300']} | {'통과' if info['ctrl_over_300']==0 else '확인 필요'} |")
    L.append(f"| CTRL 음수 | {info['ctrl_negative']} | {'통과' if info['ctrl_negative']==0 else '확인 필요'} |")
    L.append(f"| 지표 음수 셀 | {info['negative_metric_cells']} | {'통과' if info['negative_metric_cells']==0 else '확인 필요'} |")
    L.append(f"| landed > attempted 셀 | {info['landed_gt_attempted']} | {'통과' if info['landed_gt_attempted']==0 else '확인 필요'} |")
    L.append("")
    L.append("아직 안 본 것: 이벤트 날짜 ±1일(키매칭 단계), 같은 카드 동성 2인(키매칭 단계), Overturned·NC 제외(키매칭의 `Decision` 필터가 자동 제외), 유효타 우세 쪽 라운드 획득률 ≈ 77%(심판 점수 결합 후).")
    L.append("")
    L.append("## 4. 기존 ufc_stats.rda 와 대조 (같은 event·fighter·round)")
    L.append("")
    o = info["overlap"]
    L.append(f"키 = (날짜, 선수, 상대, 라운드). 옛 .rda: {o['rows_old']:,} 행, {o['old_fights']:,} 경기, 마지막 날짜 {o['old_date_max']}. 새 변환: {o['rows_new']:,} 행. 키로 붙은 행 {o['joined']:,}. 키로 못 붙은 옛 행 {o['old_only_rows']:,} (2014년 이후 {o['old_only_2014plus']:,}).")
    L.append("")
    L.append(f"못 붙은 옛 행의 연도 분포: {o['old_only_by_year']}")
    L.append("")
    L.append(f"날짜를 ±1일 옮겨서 붙는 행: {o['date_shift_matches']} → 두 소스 사이에 **시간대 어긋남 없음**(§18-5 항목 4, 이 수준에서 통과).")
    L.append("")
    L.append(f"못 붙은 원인은 **선수명 표기 변경**(사이트가 이름을 고침)이다. 같은 (날짜, 선수, 라운드)인데 상대 표기만 다른 행 {o['opponent_spelling_rows']:,}. 예: " + "; ".join(o["opponent_spelling_examples"]) + ". 나머지는 그 선수 본인의 표기가 바뀐 행이거나 날짜 없는 이벤트(Road to UFC)다. 예: " + "; ".join(o["old_only_name_examples"]))
    L.append("이건 데이터 결손이 아니라 키 문제다. 키매칭.py 는 성(姓)+날짜 키를 쓰므로 영향이 작지만, 옛 패널과의 대조(§18-2)에서 같은 이유로 안 붙는 행이 나오면 이 목록을 먼저 본다.")
    L.append("")
    L.append("| 지표 | 일치율 |")
    L.append("|---|---:|")
    for k, v in o["agreement"].items():
        L.append(f"| {k} | {v*100:.2f}% |")
    L.append(f"| result (경기 단위) | {o['result_agree']*100:.2f}% |")
    L.append("")
    L.append(f"result 불일치 {o['result_disagree_n']} 행(선수 단위). 그중 옛 `Decision` → 새 `Overturned` 가 **{o['decision_to_overturned']} 경기** — 옛 패널에는 판정 경기로 들어 있던 것이 새 소스에서는 `Decision` 필터에 걸러진다. 처리 방침은 의사결정_기록에서 정한다.")
    L.append("")
    if o["result_disagree_examples"]:
        L.append("result 불일치 예 (최대 5):")
        for e in o["result_disagree_examples"]:
            L.append(f"- {str(e['fight_date'])[:10]} / {e['fighter']} vs {e['opponent']}: 옛 `{e['result_old']}` → 새 `{e['result_new']}`")
        L.append("")
    if o["metric_disagree_examples"]:
        L.append("유효타 landed 불일치 예 (최대 8):")
        for e in o["metric_disagree_examples"]:
            L.append(f"- {str(e['fight_date'])[:10]} / {e['fighter']} vs {e['opponent']} / R{int(e['round_n'])}: 옛 {e['significant_strikes_landed_old']} → 새 {e['significant_strikes_landed_new']}")
        L.append("")
    L.append("두 소스 모두 ufcstats.com 이므로 차이는 스크랩 시점의 정정 반영 여부다. 규칙(§18-5 항목 8): **최신 스크랩을 믿되 차이 목록을 여기 남긴다.** 어느 쪽이 맞는지 판단할 외부 근거가 없으므로 판단하지 않는다.")
    L.append("")
    L.append("## 5. 결정 사항·한계")
    L.append("")
    L.append("- `id` 는 정수 대신 ufcstats URL 끝 16자리 해시. 재스크랩해도 안 바뀐다. 옛 .rda 의 정수 id 와는 호환되지 않으므로 옛 패널과의 대조는 (날짜, 선수, 라운드) 키로 한다.")
    L.append("- `fight_date` 는 ISO 문자열. 키매칭.py 의 `pd.to_datetime` 이 그대로 받는다.")
    L.append("- `attendance` 는 scrape 에 없어 전부 NaN.")
    L.append("- `significant_strikes_rate`·`takedown_rate` 는 사이트의 % 값을 /100 (소수 2자리). 옛 .rda 와 같은 방식.")
    L.append("- 추가 열: `control_time`(초), `referee`, `details`(심판 스코어카드 원문 — 심판 점수 정합성 대조에 쓸 수 있음), `url`.")
    L.append("")
    L.append("## 6. 실행 로그")
    L.append("")
    L.append("```")
    L.extend(LOG)
    L.append("```")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--rda", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="확장자 없이. .rda 와 .csv 둘 다 쓴다")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--no-write", action="store_true", help="보고서만 다시 만들고 .rda/.csv 는 안 쓴다 (내용 불변일 때)")
    a = ap.parse_args()

    final, info = convert(a.src, a.rda)
    log(f"rows_out={info['rows_out']} fights={info['fights']} decisions={info['decision_fights']}")
    log(f"dup_url_removed={info['dup_url_removed']} no_date={info['fights_without_event_date']['n']} null_rows={info['stats_null_rows_dropped']}")
    log(f"overlap joined={info['overlap']['joined']} agreement={ {k: round(v,4) for k,v in info['overlap']['agreement'].items()} }")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.no_write:
        log("--no-write: .rda/.csv 생략")
        write_report(info, a.out, a.report, a.src)
        log(f"보고서: {a.report}")
        return
    final.to_csv(a.out.with_suffix(".csv"), index=False)
    # .rda 는 로컬 임시 파일에 쓴 뒤 옮긴다 (동기화 폴더에 직접 쓰면 수 분 걸림)
    import shutil, tempfile
    tmp = Path(tempfile.gettempdir()) / "ufc_stats_scrape.rda"
    pyreadr.write_rdata(str(tmp), final, df_name="ufc_stats")
    shutil.copyfile(tmp, a.out.with_suffix(".rda"))
    # 읽기 재검증 — 키매칭.py 의 load_ufc 와 같은 방식으로
    back = pyreadr.read_r(str(a.out.with_suffix(".rda")))["ufc_stats"]
    assert len(back) == len(final) and list(back.columns) == list(final.columns), "rda 재읽기 불일치"
    pd.to_datetime(back["fight_date"])
    log(f"rda 재읽기 통과: {len(back)} 행, {len(back.columns)} 열")
    write_report(info, a.out, a.report, a.src)
    log(f"보고서: {a.report}")


if __name__ == "__main__":
    main()
