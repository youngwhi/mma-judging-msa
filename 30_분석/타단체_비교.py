#!/usr/bin/env python3
"""항목 4(+3 보조) — 타 단체 확장을 보유 데이터(SCORE mma_decisions.csv)로 먼저 본다 (2026-09-17).

왜 크롤링하지 않았나
    mmadecisions.com robots.txt가 `User-agent: * / Disallow: /` (2026-09-17 작업자 PC에서 직접 확인,
    Last-Modified 2026-09-07). CLAUDE.md 금지사항("이용약관에 어긋나는 수집")에 따라 추가 수집은 작업자 결정 전까지 보류.
    대신 이미 보관 중인 SCORE Sports Data Repository CSV(2001~2021, 5,000판정, 경기 합계·심판명 포함)에
    UFC 외 단체(Bellator 1,070 / Invicta 179 / KSW / WSOF / PFL 등)가 들어 있어 이걸로 먼저 본다.

무엇을 보나
    (1) 단체별 스플릿/머저리티 판정 비율 — 판정 갈림이 UFC 특유인가
    (2) 심판 풀 겹침 — UFC와 Bellator를 모두 본 심판 수, 그들의 단체별 소수의견률 상관 (심판 특성이 단체를 넘어 재현되는가)
    (3) Invicta FC 캔자스 공개채점(2020-03~) 전후 스플릿 비율 — 표본 작음, 방향만

사용법
    python 30_분석/타단체_비교.py --score 20_원본보관/데이터원본/mma_decisions.csv \
        --report 10_일자별/2026-09-17/4_타단체_비교.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

L: list[str] = []


def out(t: str = "") -> None:
    print(t); L.append(t)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()

    d = pd.read_csv(a.score)
    d["date"] = pd.to_datetime(d["date"])
    d["promo"] = d.event.str.extract(r"^([A-Za-z ]+?)[ :\d]")[0].str.strip()
    d["promo"] = d.promo.replace({"UFN": "UFC", "TUF": "UFC"})
    d["split"] = d.result_type.eq("Split")
    d["nonunan"] = ~d.result_type.eq("Unanimous")
    # 심판별 소수의견: judgeX_out != winner2 (경기 수준)
    for i in (1, 2, 3):
        d[f"j{i}_min"] = d[f"judge{i}_out"] != d["winner2"]

    out("# 항목 4 — 타 단체 확장: 보유 SCORE 데이터로 본 1차 결과 (2026-09-17)")
    out()
    out(f"- 자료: `{a.score.name}` {len(d):,}판정, {d.date.min():%Y-%m-%d} ~ {d.date.max():%Y-%m-%d}, 경기 합계·심판명")
    out("- **추가 크롤링은 하지 않았다.** mmadecisions.com robots.txt가 전체 차단(`User-agent: *` / `Disallow: /`)임을 "
        "2026-09-17 작업자 PC에서 `curl`로 확인했다 (HTTP Last-Modified 2026-09-07, 파일 내 템플릿 주석 'Last update: 2025-03-04'). 기존 수집분(9/7~9/9)이 이 규칙 시행 전인지 "
        "후인지는 **확인 안 됨**. 의사결정 필요 — 아래 §5")
    out()

    out("## 1. 단체별 판정 갈림")
    out()
    top = d.promo.value_counts()
    top = top[top >= 50].index
    t = d[d.promo.isin(top)].groupby("promo").agg(n=("split", "size"), split=("split", "mean"),
                                                   nonunan=("nonunan", "mean"),
                                                   y0=("date", "min"), y1=("date", "max"))
    t = t.sort_values("n", ascending=False)
    out("| 단체 | 판정 | 스플릿 | 비만장일치 | 기간 |")
    out("|---|---:|---:|---:|---|")
    for k, r in t.iterrows():
        out(f"| {k} | {int(r.n):,} | {100 * r.split:.1f}% | {100 * r.nonunan:.1f}% | {r.y0:%Y}~{r.y1:%Y} |")
    ufc, bel = d[d.promo == "UFC"], d[d.promo == "Bellator"]
    # 같은 기간(2010~2021)으로 맞춘 비교
    p0 = pd.Timestamp("2010-01-01")
    u2, bel2 = ufc[ufc.date >= p0], bel[bel.date >= p0]
    ct = np.array([[u2.split.sum(), (~u2.split).sum()], [bel2.split.sum(), (~bel2.split).sum()]])
    chi = stats.chi2_contingency(ct)
    out()
    out(f"- 2010~2021 동일 기간: UFC 스플릿 {100 * u2.split.mean():.1f}% (n={len(u2):,}) vs Bellator "
        f"{100 * bel2.split.mean():.1f}% (n={len(bel2):,}), χ² p = {chi[1]:.3f}")
    out()

    out("## 2. 심판 풀 겹침 — 심판 특성이 단체를 넘어 재현되는가")
    out()
    long = pd.concat([d[["date", "promo", f"judge{i}", f"j{i}_min", "nonunan"]]
                      .rename(columns={f"judge{i}": "judge", f"j{i}_min": "minority"}) for i in (1, 2, 3)])
    long = long.dropna(subset=["judge"])
    ju = long[long.promo == "UFC"].groupby("judge").agg(n_u=("minority", "size"), m_u=("minority", "mean"))
    jb = long[long.promo == "Bellator"].groupby("judge").agg(n_b=("minority", "size"), m_b=("minority", "mean"))
    both = ju.join(jb, how="inner")
    out(f"- UFC 심판 {len(ju):,}명, Bellator 심판 {len(jb):,}명, **양쪽 모두 {len(both):,}명**")
    both20 = both[(both.n_u >= 20) & (both.n_b >= 20)]
    out(f"- 양쪽 20판정 이상 {len(both20)}명: 경기 수준 소수의견률(UFC) 중앙값 {100 * both20.m_u.median():.1f}%, "
        f"(Bellator) {100 * both20.m_b.median():.1f}%")
    if len(both20) >= 8:
        rho = stats.spearmanr(both20.m_u, both20.m_b)
        out(f"- 같은 심판의 UFC 소수의견률 vs Bellator 소수의견률 Spearman ρ = **{rho.statistic:.3f}** "
            f"(p = {rho.pvalue:.3f}, n = {len(both20)})")
        out("  > 0에 가까우면 '심판 개인 특성'이 단체를 넘어 재현되지 않는다는 뜻 — 9/9 순열검정(p=0.242)과 같은 방향의 증거")
    # 갈린 판정만으로 (분모: 비만장일치 판정)
    ls = long[long.nonunan]
    ju2 = ls[ls.promo == "UFC"].groupby("judge").agg(n_u=("minority", "size"), m_u=("minority", "mean"))
    jb2 = ls[ls.promo == "Bellator"].groupby("judge").agg(n_b=("minority", "size"), m_b=("minority", "mean"))
    b2 = ju2.join(jb2, how="inner")
    b2 = b2[(b2.n_u >= 10) & (b2.n_b >= 10)]
    if len(b2) >= 8:
        rho2 = stats.spearmanr(b2.m_u, b2.m_b)
        out(f"- 갈린 판정만(양쪽 10건 이상, {len(b2)}명): ρ = **{rho2.statistic:.3f}** (p = {rho2.pvalue:.3f})")
    out()

    out("## 3. Invicta FC — 캔자스 공개채점(2020-03~) 전후 (항목 3 보조)")
    out()
    inv = d[d.promo == "Invicta"].copy()
    inv["kansas"] = inv.city.str.contains("Kansas", case=False, na=False)
    inv["post"] = inv.date >= pd.Timestamp("2020-03-01")
    t2 = inv.groupby(["kansas", "post"]).agg(n=("split", "size"), split=("split", "mean"), nonunan=("nonunan", "mean"))
    out("| 개최지 | 시기 | 판정 | 스플릿 | 비만장일치 |")
    out("|---|---|---:|---:|---:|")
    for (k, p), r in t2.iterrows():
        out(f"| {'캔자스' if k else '기타'} | {'2020-03 이후' if p else '이전'} | {int(r.n)} | {100 * r.split:.1f}% | {100 * r.nonunan:.1f}% |")
    kp = inv[inv.kansas & inv.post]
    out()
    out(f"- 캔자스·2020-03 이후 Invicta 판정 {len(kp)}건 — 공개채점이 실제 적용된 대회인지는 이 자료로 **확인 안 됨** "
        "(도시만 있고 채점 방식 표기 없음). 방향 참고용이며 검정력 없음")
    out()

    out("## 4. 이 결과가 프로젝트에 주는 것")
    out()
    out("- 단체별 스플릿 비율이 비슷하면 '판정 갈림 20% 안팎'은 UFC 특유가 아니라 3인 10점제 측정 시스템의 속성이라고 말할 수 있다")
    out("- 심판 풀 겹침 수치는 Phase 2 확장(심판별 표본 증가)의 기대 이득을 가늠하게 한다")
    out("- 라운드별 점수가 없어 Phase 2 본 분석(라운드 단위)에는 못 쓴다. 라운드 단위 확장은 §5의 결정 후에만 가능")
    out()
    out("## 5. 결정 필요 — mmadecisions 수집 방침")
    out()
    out("robots.txt 전체 차단이 확인된 이상 선택지는 셋이다.")
    out()
    out("1. **추가 수집 중단, 기존 수집분만 사용** — 보고서 '데이터' 절에 수집 시점과 robots.txt 확인 사실을 명시. 가장 안전")
    out("2. 사이트 운영자에게 연구 목적 사용 허가를 요청 — 답이 오면 재개")
    out("3. 기존 수집분도 사용 보류 — 프로젝트 전체가 멈추므로 권하지 않음. 다만 정직하게 기록은 남긴다")
    out()
    out("내 판단은 1이다. 근거: 수집은 이미 끝났고, 학술·비상업 용도이며, 원본을 재배포하지 않는다는 CLAUDE.md 원칙이 있다. "
        "다만 이건 작업자가 결정할 문제라 여기서는 확정하지 않는다.")

    concl = ["## 0. 결론", "",
             f"UFC 외 단체도 판정 갈림 비율이 비슷하다 (2010~2021 UFC 스플릿 {100 * u2.split.mean():.1f}% vs Bellator "
             f"{100 * bel2.split.mean():.1f}%, p = {chi[1]:.3f}). UFC·Bellator를 모두 본 심판 {len(both):,}명 중 양쪽 20판정 이상 "
             f"{len(both20)}명의 단체 간 소수의견률 상관은 ρ = {rho.statistic:.2f} (p = {rho.pvalue:.2f}). "
             "추가 크롤링은 robots.txt 전체 차단 확인으로 보류했다 (§5 결정 필요).", ""]
    L[2:2] = concl
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"\n보고서 저장: {a.report}")


if __name__ == "__main__":
    main()
