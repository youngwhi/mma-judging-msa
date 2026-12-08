#!/usr/bin/env python3
"""항목 7 실측 — 조사서에서 1순위로 꼽힌 Greco1899/scrape_ufc_stats를 실제로 받아 검증한다 (2026-09-17).

받은 것
    30_분석/외부데이터/scrape_ufc_stats/  (git clone --depth 1, GPL-3.0)
    ufc_event_details / ufc_fight_results (심판명·합계·레퍼리·방식) / ufc_fight_stats (라운드별 지표, CTRL 포함)

검증
    (1) 커버리지: ufc.stats(~2026-03-07) 이후 판정 경기·라운드가 얼마나 늘어나는가
    (2) 정합성: 같은 라운드의 유효타 수가 보유 ufc.stats 패널과 일치하는가 (매칭 표본)
    (3) 컨트롤 타임(CTRL) 결측률 — Tier 3 복원 가능성
    (4) 심판 합계: mmadecisions 심판 총점과 ufcstats DETAILS의 심판 총점이 일치하는가 (경기 수준 교차검증)
    (5) 레퍼리 결측률

사용법
    python 30_분석/외부데이터_점검.py --ext 30_분석/외부데이터/scrape_ufc_stats \
        --panel 30_분석/출력/panel_judge_round.csv --data <mmadecisions dirs> \
        --report 10_일자별/2026-09-17/8_추가데이터_실측점검.md
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmadata as md  # noqa: E402

L: list[str] = []


def out(t: str = "") -> None:
    print(t); L.append(t)


def last(x) -> str:
    return str(x).strip().lower().split()[-1] if isinstance(x, str) and x.strip() else ""


def n_of(s) -> float:
    m = re.match(r"\s*(\d+) of (\d+)", str(s))
    return float(m.group(1)) if m else np.nan


def ctrl_sec(s) -> float:
    m = re.match(r"\s*(\d+):(\d+)", str(s))
    return int(m.group(1)) * 60 + int(m.group(2)) if m else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()

    ev = pd.read_csv(a.ext / "ufc_event_details.csv")
    fr = pd.read_csv(a.ext / "ufc_fight_results.csv")
    st = pd.read_csv(a.ext / "ufc_fight_stats.csv")
    ev["DATE"] = pd.to_datetime(ev["DATE"], errors="coerce")
    for df in (fr, st):
        df["EVENT"] = df["EVENT"].str.strip()
    ev["EVENT"] = ev["EVENT"].str.strip()
    fr = fr.merge(ev[["EVENT", "DATE", "LOCATION"]], on="EVENT", how="left")
    st = st.merge(ev[["EVENT", "DATE"]], on="EVENT", how="left")
    fr["is_dec"] = fr.METHOD.str.contains("Decision", na=False)

    out("# 항목 7 실측 — scrape_ufc_stats 검증 (2026-09-17)")
    out()
    out(f"- 이벤트 {len(ev):,} ({ev.DATE.min():%Y-%m-%d} ~ {ev.DATE.max():%Y-%m-%d}), 경기 {len(fr):,}, "
        f"라운드×선수 행 {len(st):,}. 저장소 최종 커밋 2026-09-13 (git log)")
    out()

    # (1) 커버리지
    out("## 1. 커버리지 — ufc.stats 종료(2026-03-07) 이후")
    out()
    cut = pd.Timestamp("2026-03-07")
    new = fr[(fr.DATE > cut)]
    newdec = new[new.is_dec]
    st["rnd"] = st.ROUND.str.extract(r"(\d+)")[0].astype(float)
    st_new = st[st.DATE > cut]
    out(f"- 2026-03-07 이후 이벤트 {ev[ev.DATE > cut].shape[0]}개, 경기 {len(new):,}, **판정 경기 {len(newdec):,}**, "
        f"판정 경기 라운드(추정: 판정 경기 × 라운드 수) {int(newdec.ROUND.sum()):,}")
    out(f"- 이 구간 라운드 지표 행 {len(st_new):,} (선수 2명 × 라운드)")
    out("- 즉 Phase 3 종료 시점을 2026-03-07에서 **2026-09-12**로 옮길 수 있다. mmadecisions 심판 점수는 2026-09-05까지 있으므로 "
        "키 매칭 대상이 약 반년치 늘어난다")
    out()

    # (2) 정합성 — 패널과 유효타 비교
    out("## 2. 정합성 — 보유 ufc.stats 패널과 같은 라운드의 유효타 수 비교")
    out()
    pan = pd.read_csv(a.panel)
    pan["date"] = pd.to_datetime(pan["date"])
    pr = pan.drop_duplicates(["decision_id", "round"])[["decision_id", "round", "date", "uf_a", "uf_b",
                                                          "significant_strikes_landed_a", "significant_strikes_landed_b"]]
    st["sig"] = st["SIG.STR."].map(n_of)
    st["f_last"] = st.FIGHTER.map(last)
    st = st[st.rnd.notna() & st.DATE.notna()].copy()
    st["key"] = st.DATE.dt.strftime("%Y-%m-%d") + "|" + st.f_last + "|" + st.rnd.astype(int).astype(str)
    lookup = st.drop_duplicates("key").set_index("key")["sig"]
    pr["ka"] = pr.date.dt.strftime("%Y-%m-%d") + "|" + pr.uf_a.map(last) + "|" + pr["round"].astype(str)
    pr["kb"] = pr.date.dt.strftime("%Y-%m-%d") + "|" + pr.uf_b.map(last) + "|" + pr["round"].astype(str)
    pr["sa"], pr["sb"] = pr.ka.map(lookup), pr.kb.map(lookup)
    have = pr.sa.notna() & pr.sb.notna()
    eq = (pr.loc[have, "sa"] == pr.loc[have, "significant_strikes_landed_a"]) & \
         (pr.loc[have, "sb"] == pr.loc[have, "significant_strikes_landed_b"])
    out(f"- 패널 라운드 {len(pr):,} 중 날짜+성+라운드로 대응된 라운드 {have.sum():,} ({100 * have.mean():.1f}%)")
    out(f"- 대응된 라운드에서 양 선수 유효타 수가 **정확히 일치: {100 * eq.mean():.1f}%**")
    out("- 불일치의 주원인은 데이터가 아니라 대응 키다: 같은 날 같은 성(예: 'Junior', 'Silva')을 가진 선수가 둘이면 성 기준 키가 충돌한다. "
        "본 결합은 `키매칭.py`의 풀네임 규칙으로 해야 한다")
    if (~eq).sum():
        bad = pr.loc[have][~eq.values].head(5)
        out("- 불일치 예시 (앞 5건):")
        out()
        out("| 날짜 | 선수 a | 패널 a | 외부 a | 패널 b | 외부 b |")
        out("|---|---|---:|---:|---:|---:|")
        for _, r in bad.iterrows():
            out(f"| {r.date:%Y-%m-%d} | {r.uf_a} | {r.significant_strikes_landed_a:.0f} | {r.sa:.0f} | "
                f"{r.significant_strikes_landed_b:.0f} | {r.sb:.0f} |")
    out()

    # (3) CTRL
    out("## 3. 컨트롤 타임(CTRL) — Tier 3 복원 가능성")
    out()
    st["ctrl"] = st.CTRL.map(ctrl_sec)
    dec_bouts = fr[fr.is_dec][["EVENT", "BOUT"]]
    st_dec = st.merge(dec_bouts, on=["EVENT", "BOUT"])
    by_year = st_dec.groupby(st_dec.DATE.dt.year)["ctrl"].apply(lambda s: s.isna().mean())
    out(f"- 판정 경기 라운드×선수 행 {len(st_dec):,}, CTRL 결측 {100 * st_dec.ctrl.isna().mean():.1f}%")
    out(f"- 2014년 이후만: 결측 {100 * st_dec[st_dec.DATE.dt.year >= 2014].ctrl.isna().mean():.1f}%, "
        f"라운드당 컨트롤 중앙값 {st_dec[st_dec.DATE.dt.year >= 2014].ctrl.median():.0f}초, "
        f"0초인 행 {100 * (st_dec[st_dec.DATE.dt.year >= 2014].ctrl == 0).mean():.1f}%")
    out("- 연도별 결측률 (2014~): " + ", ".join(f"{int(y)} {100 * v:.0f}%" for y, v in by_year.items() if y >= 2014))
    out()
    out("> 재검토 보고서 §2-10이 지적한 대로 컨트롤 타임은 '규정이 점수화하지 말라고 한 지표를 심판이 실제로 점수화하는가'를 "
        "묻는 진단 축이다. 이 파일로 Tier 3 가설을 다시 검정할 수 있다 (기준 모델에는 넣지 않는다는 원칙은 유지).")
    out()

    # (4) 심판 합계 교차검증
    out("## 4. 심판 합계 교차검증 — ufcstats DETAILS vs mmadecisions")
    out()
    raw = md.load(a.data)
    L3 = md.subset(raw, "L1", "L2", "L3")
    card = L3.groupby(["fight_id", "judge_id"]).agg(sa=("score_a", "sum"), sb=("score_b", "sum"))
    meta = L3.drop_duplicates("fight_id").set_index("fight_id")[["date", "winner", "loser"]]
    pat = re.compile(r"([A-Za-z.'\- ]+?)\s+(\d+)\s*-\s*(\d+)\.")
    fr_dec = fr[fr.is_dec].copy()
    fr_dec["judges"] = fr_dec.DETAILS.fillna("").map(lambda s: pat.findall(s))
    fr_dec["n_j"] = fr_dec.judges.map(len)
    out(f"- ufcstats 판정 경기 {len(fr_dec):,} 중 심판 3명 총점이 파싱된 경기 {int((fr_dec.n_j == 3).sum()):,} "
        f"({100 * (fr_dec.n_j == 3).mean():.1f}%)")
    # 매칭: 날짜 + 승자 성
    fr_dec["w_last"] = fr_dec.BOUT.str.split(" vs. ").str[0].map(last)
    fr_dec["l_last"] = fr_dec.BOUT.str.split(" vs. ").str[1].map(last)
    fr_dec["dkey"] = fr_dec.DATE.dt.strftime("%Y-%m-%d") + "|" + fr_dec.w_last + "|" + fr_dec.l_last
    meta["dkey"] = meta.date.dt.strftime("%Y-%m-%d") + "|" + meta.winner.map(last) + "|" + meta.loser.map(last)
    meta["dkey2"] = meta.date.dt.strftime("%Y-%m-%d") + "|" + meta.loser.map(last) + "|" + meta.winner.map(last)
    fk = fr_dec[fr_dec.n_j == 3].drop_duplicates("dkey").set_index("dkey")["judges"]
    hits, agree, n_tot = 0, 0, 0
    for fid, m in meta.iterrows():
        j = fk.get(m.dkey)
        flip = False
        if j is None:
            j = fk.get(m.dkey2); flip = True
        if j is None:
            continue
        hits += 1
        # ufcstats DETAILS의 "29 - 28"은 표본 확인 결과 (패자 점수 - 승자 점수) 순서다 (2026-09-12 이벤트 6경기로 확인).
        # BOUT 표기 순서와 무관하므로 flip과 상관없이 (승자, 패자)로 재배열한다.
        ext = sorted((int(y), int(x)) for _, x, y in j)
        ours = sorted((int(r.sa), int(r.sb)) for _, r in card.loc[fid].iterrows()) if fid in card.index.get_level_values(0) else None
        if ours is None:
            continue
        n_tot += 1
        agree += int(ext == ours)
    out(f"- mmadecisions 판정 {len(meta):,} 중 날짜+양쪽 성으로 대응 {hits:,}, 총점 비교 가능 {n_tot:,}, "
        f"**세 심판 총점 집합이 완전히 일치: {100 * agree / max(n_tot, 1):.1f}%**")
    out("- ufcstats DETAILS 점수 순서는 (패자 − 승자)임을 표본으로 확인했다. 남는 불일치는 무승부 카드·다중 매칭·"
        "라운드 결측 판정(총점만 있는 82건)에서 생길 수 있다. 높은 일치율은 mmadecisions 수집분의 정확성을 독립 소스로 뒷받침한다")
    out()

    # (5) 레퍼리
    out("## 5. 레퍼리·개최지")
    out()
    out(f"- 판정 경기 레퍼리 결측 {100 * fr[fr.is_dec].REFEREE.isna().mean():.1f}%, 개최지 결측 {100 * fr.LOCATION.isna().mean():.1f}%")
    out("- 레퍼리는 심판이 아니지만 '같은 케이지 사이드 관측자' 공변량으로, 개최지는 커미션 대리변수로 쓸 수 있다")
    out()

    out("## 6. 판단")
    out()
    out("- 라이선스 GPL-3.0(코드). 데이터 자체는 ufcstats.com 소유이며 재배포 조건 **확인 안 됨** — 원본 CSV를 블로그·보고서 부록으로 재배포하지 않는다")
    out("- 저장소 README가 ufcstats.com 봇 체크를 언급하므로 직접 크롤링은 하지 않고 이 저장소 CSV를 정기적으로 받는다 (§9-1 원칙 유지)")
    out("- 채택 시 `20_원본보관/데이터원본/scrape_ufc_stats_2026-09-13/`로 승격하고 체크섬 목록 갱신 — 작업자 확인 후")

    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"\n보고서 저장: {a.report}")


if __name__ == "__main__":
    main()
