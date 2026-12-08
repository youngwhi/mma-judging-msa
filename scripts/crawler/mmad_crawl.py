#!/usr/bin/env python3
"""mmadecisions.com에서 라운드×심판 판정 점수를 수집한다.

MSA의 핵심 종속변수는 '심판 한 명이 한 라운드에 매긴 점수'다. 공식 데이터셋(SCORE CSV)은
경기 단위 합산 점수만 주므로 라운드 단위 분해가 불가능하다. 이 크롤러가 그 공백을 메운다.

수집 단계
    1) 연도 페이지    /decisions-by-event/{year}/   -> 이벤트 목록
    2) 이벤트 페이지  /event/{id}/{slug}            -> 판정 링크 목록
    3) 판정 페이지    /decision/{id}/{slug}         -> 심판별 라운드 점수

수집 예절 (00_기획/의사결정_기록.md §9-2)
    - 요청 간격 기본 2.5초(지터 포함). --delay로 조정하되 낮추지 말 것
    - 서버가 Apache Tomcat 기반의 오래된 구조다. 동시 요청하지 않는다
    - robots.txt 없음(404, 2026-09-07 확인) = 명시적 금지 없음. 그래도 간격은 지킨다

중단 재개
    받은 HTML을 --cache 폴더에 그대로 저장한다. 다시 실행하면 이미 받은 페이지는
    건너뛴다. 파싱만 다시 하고 싶으면 --parse-only를 쓴다(네트워크 요청 0건).

사용법
    python mmad_crawl.py --years 2025 2026 --out ./out
    python mmad_crawl.py --years 2025 2026 --out ./out --parse-only
    python mmad_crawl.py --years 2026 --out ./out --promotion UFC

출력
    events.csv         이벤트 목록
    decisions.csv      경기 단위 메타 (승자, 판정유형, 심판 총점)
    scores_long.csv    ★ 라운드 x 심판 롱 포맷 — 분석의 입력
    media_scores.csv   미디어 스코어카드 (합산 점수만 존재)
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from bs4 import BeautifulSoup

BASE = "https://mmadecisions.com"
UA = "Mozilla/5.0 (academic research; industrial engineering capstone; contact via site owner)"

# ── 네트워크 ────────────────────────────────────────────────────────────────


def fetch(url: str, cache: Path, delay: float, retries: int = 3) -> str | None:
    """URL을 받아 캐시에 저장하고 본문을 돌려준다. 캐시에 있으면 요청하지 않는다."""
    key = re.sub(r"[^A-Za-z0-9._-]", "_", url.replace(BASE, "").strip("/")) or "index"
    path = cache / f"{key}.html"
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace")

    # 이벤트 슬러그에 악센트 문자가 섞여 있다(예: UFC-134-Silva-vs-Okami의 Minotauro 표기).
    # urllib은 요청 라인을 ascii로 인코딩하므로 경로를 퍼센트 인코딩하지 않으면 죽는다.
    parts = urlsplit(url)
    req_url = urlunsplit((parts.scheme, parts.netloc,
                          quote(parts.path, safe="/%"), parts.query, parts.fragment))

    for attempt in range(1, retries + 1):
        try:
            req = Request(req_url, headers={"User-Agent": UA})
            with urlopen(req, timeout=30) as r:
                body = r.read().decode("utf-8", errors="replace")
            path.write_text(body, encoding="utf-8")
            # 요청을 실제로 보냈을 때만 대기한다. 캐시 적중에는 대기하지 않는다.
            time.sleep(delay + random.uniform(0, 0.6))
            return body
        except HTTPError as e:
            if e.code == 404:
                print(f"    404 {url}", file=sys.stderr)
                return None
            wait = delay * (2 ** attempt)
            print(f"    HTTP {e.code}, {wait:.1f}s 후 재시도 ({attempt}/{retries})", file=sys.stderr)
            time.sleep(wait)
        except (URLError, TimeoutError) as e:
            wait = delay * (2 ** attempt)
            print(f"    {type(e).__name__}, {wait:.1f}s 후 재시도 ({attempt}/{retries})", file=sys.stderr)
            time.sleep(wait)
    print(f"    포기: {url}", file=sys.stderr)
    return None


# ── 파싱 ────────────────────────────────────────────────────────────────────


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip()


def parse_year(body: str) -> list[dict]:
    """연도 페이지에서 (event_id, slug)를 순서대로 뽑는다."""
    out, seen = [], set()
    for eid, slug in re.findall(r'event/(\d+)/([^"\s>]+)', body):
        if eid in seen:
            continue
        seen.add(eid)
        out.append({"event_id": eid, "slug": slug, "event_name": unquote(slug).replace("-", " ")})
    return out


def parse_event(body: str) -> list[str]:
    """이벤트 페이지에서 decision id를 뽑는다."""
    out, seen = [], set()
    for did in re.findall(r"decision/(\d+)/", body):
        if did not in seen:
            seen.add(did)
            out.append(did)
    return out


def parse_decision(body: str, decision_id: str):
    """판정 페이지 하나를 (메타, 심판점수, 미디어점수, 팬 라운드분포)로 파싱한다.

    주의: td가 중첩돼 있어서 상위 td를 그대로 읽으면 페이지 전체 텍스트가 한 셀에 들어온다.
    자식 td가 없는 '리프 셀'만 써야 셀 간 인접 관계가 의미를 갖는다.
    """
    soup = BeautifulSoup(body, "lxml")
    cells = [c for c in (clean(td.get_text(" ")) for td in soup.find_all("td")
                         if not td.find("td")) if c]

    meta: dict = {"decision_id": decision_id}

    # 승자/패자: "선수A" / "defeats" / "선수B" 세 리프 셀이 연속으로 온다
    for i, c in enumerate(cells):
        if c.lower() == "defeats" and i >= 1 and i + 1 < len(cells):
            meta["winner"], meta["loser"] = cells[i - 1], cells[i + 1]
            break

    # 이벤트 / 날짜 / 장소가 한 셀에 붙어 있다
    #   "UFC Fight Night 287: Hooker vs. Parnasse September 05, 2026 Paris, France"
    # 월 이름은 3글자(May)~9글자(September)다. [a-z]{2}로 고정하면 September에서 깨진다.
    for c in cells:
        m = re.search(r"([A-Z][a-z]{2,8} \d{1,2}, \d{4})", c)
        if m and len(c) < 200:
            meta["event_name"] = clean(c[: m.start()])
            meta["event_date"] = m.group(1)
            meta["location"] = clean(c[m.end():])
            break

    for c in cells:
        if c.upper().startswith("REFEREE:"):
            meta["referee"] = clean(c.split(":", 1)[1])
            break

    # ── 심판별 라운드 점수 ──
    # 구조: <td class="judge"><a href="judge/{id}/{slug}">이름</a></td>
    #       그 아래 top-row 에 두 선수 이름, 이어서 <tr class="decision"> 라운드 행들
    scores: list[dict] = []
    for jcell in soup.find_all("td", class_="judge"):
        a = jcell.find("a", href=re.compile(r"judge/\d+/"))
        if not a:
            continue
        jid = re.search(r"judge/(\d+)/", a["href"]).group(1)
        jname = clean(a.get_text(" "))

        table = jcell.find_parent("table")
        if table is None:
            continue

        # 헤더에서 두 선수 이름 (ROUND | A | B)
        fa = fb = None
        for tr in table.find_all("tr"):
            row = [clean(td.get_text(" ")) for td in tr.find_all("td")]
            if len(row) == 3 and row[0].upper() == "ROUND":
                fa, fb = row[1], row[2]
                break
        if fa is None:
            continue

        for tr in table.find_all("tr", class_="decision"):
            row = [clean(td.get_text(" ")) for td in tr.find_all("td")]
            if len(row) != 3:
                continue
            rnd, sa, sb = row
            if not (rnd.isdigit() and sa.isdigit() and sb.isdigit()):
                continue
            scores.append({
                "decision_id": decision_id,
                "judge_id": jid,
                "judge_name": jname,
                "round": int(rnd),
                "fighter_a": fa, "score_a": int(sa),
                "fighter_b": fb, "score_b": int(sb),
            })

    # ── 미디어 스코어카드 ──
    # 합산 점수만 있고 라운드별은 없다. 별도 측정자 집단으로 쓰되 라운드 단위 분석에는 못 쓴다.
    media: list[dict] = []
    idx = next((i for i, c in enumerate(cells) if c.upper().startswith("MEDIA SCORES")), None)
    if idx is not None:
        i = idx + 1
        while i + 2 < len(cells):
            who, sc, win = cells[i], cells[i + 1], cells[i + 2]
            if not re.fullmatch(r"\d{1,2}-\d{1,2}", sc):
                break
            media.append({"decision_id": decision_id, "outlet": who, "score": sc, "winner": win})
            i += 3

    # ── 팬 스코어카드 ──
    # 미디어와 달리 **라운드별 분포**가 있다. 구조:
    #   'ROUND 1', '10-9', 'Ruziboev', '90.6%', '10-9', 'Page', '9.4%', 'ROUND 2', ...
    # 마지막에 'NN SCORECARDS SUBMITTED'.
    # §3-2에서 팬 점수를 참값이 아니라 '논란 지표'로 쓰기로 했으므로 이 분포가 그 입력이다.
    fan: list[dict] = []
    idx = next((i for i, c in enumerate(cells) if c.upper().startswith("FAN SCORING")), None)
    if idx is not None:
        cur = None
        for c in cells[idx:]:
            m = re.fullmatch(r"ROUND (\d+)", c, re.I)
            if m:
                cur, buf = int(m.group(1)), []
                continue
            if m2 := re.fullmatch(r"(\d+) SCORECARDS SUBMITTED", c, re.I):
                meta["fan_scorecards"] = int(m2.group(1))
                break
            if cur is None:
                continue
            if re.fullmatch(r"\d{1,2}-\d{1,2}", c):
                buf = [c]
            elif re.fullmatch(r"[\d.]+%", c) and len(buf) == 2:
                fan.append({"decision_id": decision_id, "round": cur,
                            "score": buf[0], "fighter": buf[1],
                            "pct": float(c.rstrip("%"))})
                buf = []
            elif buf:
                buf.append(c)

    return meta, scores, media, fan


# ── 실행 ────────────────────────────────────────────────────────────────────


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  저장: {path.name} ({len(rows):,}행)")


def main() -> None:
    ap = argparse.ArgumentParser(description="mmadecisions 라운드x심판 점수 수집")
    ap.add_argument("--years", nargs="+", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None, help="기본값: <out>/_cache")
    ap.add_argument("--delay", type=float, default=2.5, help="요청 간격(초). 낮추지 말 것")
    ap.add_argument("--promotion", default=None, help="이벤트명 접두 필터 (예: UFC)")
    ap.add_argument("--parse-only", action="store_true", help="네트워크 요청 없이 캐시만 파싱")
    ap.add_argument("--limit-events", type=int, default=None, help="이벤트 수 제한(파일럿용)")
    args = ap.parse_args()

    cache = args.cache or (args.out / "_cache")
    cache.mkdir(parents=True, exist_ok=True)
    delay = 0.0 if args.parse_only else args.delay

    def get(url: str) -> str | None:
        key = re.sub(r"[^A-Za-z0-9._-]", "_", url.replace(BASE, "").strip("/")) or "index"
        p = cache / f"{key}.html"
        if args.parse_only:
            return p.read_text(encoding="utf-8", errors="replace") if p.exists() else None
        return fetch(url, cache, delay)

    # 1단계 — 이벤트 목록
    events: list[dict] = []
    for y in args.years:
        body = get(f"{BASE}/decisions-by-event/{y}/")
        if not body:
            print(f"[{y}] 받기 실패", file=sys.stderr)
            continue
        found = parse_year(body)
        for e in found:
            e["year"] = y
        if args.promotion:
            found = [e for e in found if e["event_name"].upper().startswith(args.promotion.upper())]
        print(f"[{y}] 이벤트 {len(found)}개")
        events.extend(found)

    if args.limit_events:
        events = events[: args.limit_events]

    # 2단계 — 이벤트별 판정 목록
    pairs: list[tuple[str, str]] = []   # (event_id, decision_id)
    for n, e in enumerate(events, 1):
        body = get(f"{BASE}/event/{e['event_id']}/{e['slug']}")
        if not body:
            continue
        dids = parse_event(body)
        e["n_decisions"] = len(dids)
        pairs.extend((e["event_id"], d) for d in dids)
        print(f"  ({n}/{len(events)}) {e['event_name'][:45]:45s} 판정 {len(dids)}건")

    # 3단계 — 판정 페이지
    # slug는 아무 값이나 있으면 된다("x"). 비어 있으면 405, 없으면 404가 나온다.
    metas, scores, media, fans = [], [], [], []
    for n, (eid, did) in enumerate(pairs, 1):
        body = get(f"{BASE}/decision/{did}/x")
        if not body:
            continue
        meta, sc, md, fn = parse_decision(body, did)
        meta["event_id"] = eid
        metas.append(meta)
        scores.extend(sc)
        media.extend(md)
        fans.extend(fn)
        if n % 25 == 0:
            print(f"  판정 {n}/{len(pairs)} 처리")

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "events.csv", events,
              ["year", "event_id", "event_name", "slug", "n_decisions"])
    write_csv(args.out / "decisions.csv", metas,
              ["decision_id", "event_id", "event_name", "event_date", "location",
               "referee", "winner", "loser", "fan_scorecards"])
    write_csv(args.out / "scores_long.csv", scores,
              ["decision_id", "judge_id", "judge_name", "round",
               "fighter_a", "score_a", "fighter_b", "score_b"])
    write_csv(args.out / "media_scores.csv", media,
              ["decision_id", "outlet", "score", "winner"])
    write_csv(args.out / "fan_rounds.csv", fans,
              ["decision_id", "round", "score", "fighter", "pct"])

    print(f"\n이벤트 {len(events):,} / 판정 {len(metas):,} / 라운드×심판 {len(scores):,}행")


if __name__ == "__main__":
    main()
