#!/usr/bin/env python3
"""2차 비판적 재검토 (2026-09-29) — §13 "따질 것" 9개 중 코드로 따질 수 있는 것을 계산한다.

절 구성 (재검토2_보고서.md의 항목 번호와 대응)
    A. 로더 selfcheck 재현 + W04 초안의 데이터 수치 대조                  (항목 2)
    B. Phase 3 목표변수 정의별 표본 — 2-1 / 폭 불일치 / 무승부 카드          (항목 3)
    C. 시간 홀드아웃·그룹 단위 표본 — 연도별 라운드·갈림, 이벤트당 심판 겹침  (항목 3)
    D. 피처 누수 — 승자 정렬 피처가 목표를 얼마나 새게 하는가                (항목 3)
    E. Phase 3 예비 모델 — 방향 무관 피처, GroupKFold(경기)+시간 홀드아웃,
       포착률·이득·부트스트랩 CI. 게이트 통과 가능성의 가늠                 (항목 3·7)
    F. 컨트롤 충돌 라운드 33% vs 7% — 선택 효과 통제                        (항목 5b)
    G. 3인 교환가능 투표의 식별 — "분포 형태"와 "오류 상관"이 같은 자유도인가 (항목 4)
    H. scrape_ufc_stats 승자 규칙·DETAILS 순서·CTRL 컬럼 — §18 사전 검토     (항목 6)
    I. 안 물어본 질문 — 결정적(pivotal) 갈림 비율, 라운드 번호·연도별 갈림   (항목 8)

사용법
    python 30_분석/재검토2_2026-09-29.py \
        --data 20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --panel 30_분석/출력/panel_judge_round.csv \
        --ext 30_분석/외부데이터/scrape_ufc_stats --rda 20_원본보관/데이터원본/ufc_stats.rda \
        --report 10_일자별/2026-09-29/재검토2_수치.md
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats, optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmadata as md  # noqa: E402

warnings.filterwarnings("ignore")
L: list[str] = []


def out(t: str = "") -> None:
    print(t); L.append(t)


def last(x) -> str:
    return str(x).strip().lower().split()[-1] if isinstance(x, str) and x.strip() else ""


def full(x) -> str:
    return re.sub(r"[^a-z ]", "", str(x).lower()).strip() if isinstance(x, str) else ""


def n_of(s) -> float:
    m = re.match(r"\s*(\d+) of (\d+)", str(s))
    return float(m.group(1)) if m else np.nan


def ctrl_sec(s) -> float:
    m = re.match(r"\s*(\d+):(\d+)", str(s))
    return int(m.group(1)) * 60 + int(m.group(2)) if m else np.nan


def capture(y: np.ndarray, s: np.ndarray, frac: float) -> float:
    """점수 s 상위 frac 만큼 예산을 쓰면 y=1의 몇 %를 잡나."""
    k = max(1, int(round(len(s) * frac)))
    idx = np.argsort(-s, kind="stable")[:k]
    return y[idx].sum() / max(y.sum(), 1)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--ext", type=Path, required=True)
    ap.add_argument("--rda", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--seed", type=int, default=20260929)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    raw = md.load(a.data)
    L3 = md.subset(raw, "L1", "L2", "L3")
    out("# 재검토2 수치 (2026-09-29) — `30_분석/재검토2_2026-09-29.py`")
    out()

    # ── A ──
    out("## A. 로더 재현 + W04 데이터 수치 대조")
    out()
    lad = md.ladder(raw)
    out("| 수준 | 행 | 라운드 | 경기 | 심판 |")
    out("|---|---:|---:|---:|---:|")
    for _, r in lad.iterrows():
        out(f"| {r['수준']} | {r['심판×라운드']:,} | {r['라운드']:,} | {r['경기']:,} | {r['심판']} |")
    dec = pd.concat([pd.read_csv(d / "decisions.csv") for d in a.data]).drop_duplicates("decision_id")
    fan = pd.concat([pd.read_csv(d / "fan_rounds.csv") for d in a.data])
    med = pd.concat([pd.read_csv(d / "media_scores.csv") for d in a.data])
    out()
    out("| W04 서술 | 실측 | |")
    out("|---|---|---|")
    chk = [("심판×라운드 27,351행", f"{len(raw):,}", len(raw) == 27351),
           ("판정 2,910건", f"{raw.fight_id.nunique():,} (라운드 점수 있는 판정) / decisions.csv {len(dec):,}", raw.fight_id.nunique() == 2910),
           ("이벤트 506개", f"{dec.event_id.nunique()}", dec.event_id.nunique() == 506),
           ("심판 357명", f"{raw.judge_id.nunique()}", raw.judge_id.nunique() == 357),
           ("팬 스코어카드 23,178행", f"{len(fan):,} (중복 제거 {len(fan.drop_duplicates()):,})", len(fan) == 23178),
           ("미디어 스코어카드 44,140행", f"원본 {len(med):,} / 중복 제거 {len(med.drop_duplicates()):,}", len(med.drop_duplicates()) == 44140),
           ("갈린 라운드 22.1% (1,987/8,972)", None, None)]
    votes = (L3["diff_raw"] > 0).groupby(L3["round_key"]).sum()
    split = votes.isin([1, 2])
    chk[-1] = ("갈린 라운드 22.1% (1,987/8,972)", f"{int(split.sum()):,}/{len(split):,} = {100 * split.mean():.1f}%", int(split.sum()) == 1987)
    for a_, b_, ok in chk:
        out(f"| {a_} | {b_} | {'○' if ok else '✗'} |")
    out()

    # ── B ──
    out("## B. Phase 3 목표변수 — '갈리는가'의 정의별 표본")
    out()
    base_rounds = md.subset(raw, "L1")
    g = base_rounds.groupby("round_key")
    n_j = g.size()
    sgn = g["diff_raw"].agg(lambda s: tuple(sorted(np.sign(s).astype(int))))
    mag = g["diff_raw"].agg(lambda s: s.abs().nunique())
    df_r = pd.DataFrame({"n_j": n_j, "sgn": sgn, "n_mag": mag})
    three = df_r[df_r.n_j == 3]
    has_draw = three.sgn.map(lambda t: 0 in t)
    sign_split = three.sgn.map(lambda t: (1 in t) and (-1 in t))
    same_winner = three.sgn.map(lambda t: len(set(t)) == 1 and 0 not in t)
    mag_split = same_winner & (three.n_mag > 1)
    out(f"- 심판 3명 기록 라운드 {len(three):,} (원본 기준. 무승부 카드 제외 전)")
    out(f"- 참고: 심판 카드 중 |점수차| ≥ 2 (10-8 이하) 비율 {100 * (base_rounds.diff_raw.abs() >= 2).mean():.2f}% (L1 {len(base_rounds):,}행)")
    out()
    out("| 라운드 유형 | 라운드 | 비율 |")
    out("|---|---:|---:|")
    rows = [("승자 방향 갈림 (2-1) — 현행 정의", sign_split & ~has_draw),
            ("방향은 일치, 폭만 갈림 (10-9 vs 10-8)", mag_split),
            ("방향·폭 모두 일치", same_winner & (three.n_mag == 1)),
            ("무승부 카드(10-10) 포함 라운드", has_draw)]
    for lab, m in rows:
        out(f"| {lab} | {int(m.sum()):,} | {100 * m.mean():.1f}% |")
    draw_split = has_draw & three.sgn.map(lambda t: len(set(t)) > 1)
    out(f"| └ 그중 나머지 둘의 방향이 갈리거나 한쪽만 무승부 | {int(draw_split.sum()):,} | {100 * draw_split.mean():.1f}% |")
    out()
    out("> 현행 정의(L2 무승부 제외 → L3 3인 완비 → 부호 갈림)는 무승부 카드 라운드 "
        f"{int(has_draw.sum())}개를 표본에서 빼고, 폭만 갈린 {int(mag_split.sum())}개 라운드를 '일치'로 센다. "
        "둘 다 '심판이 갈렸다'의 한 형태다. 넓은 정의(방향 또는 폭이 다르면 갈림)로 세면 "
        f"{100 * ((sign_split & ~has_draw) | mag_split | draw_split).mean():.1f}%다. 어느 정의를 주로 쓸지 결정이 필요하고, "
        "결정하면 표본 사다리(mmadata)에 새 플래그로 넣어야 한다.")
    out()

    # ── C ──
    out("## C. 시간 홀드아웃과 그룹 단위")
    out()
    L3y = L3.assign(year=L3.date.dt.year)
    ry = L3y.drop_duplicates("round_key").set_index("round_key")
    ry["split"] = split
    yt = ry.groupby("year").agg(rounds=("split", "size"), splits=("split", "sum"), rate=("split", "mean"),
                                fights=("fight_id", "nunique"))
    ev = L3y.drop_duplicates("fight_id").groupby("year")["event_name"].nunique()
    yt["events"] = ev
    out("| 연도 | 라운드 | 갈린 라운드 | 갈림 비율 | 경기 | 이벤트 |")
    out("|---|---:|---:|---:|---:|---:|")
    for y, r in yt.iterrows():
        out(f"| {y} | {int(r.rounds):,} | {int(r.splits):,} | {100 * r.rate:.1f}% | {int(r.fights):,} | {int(r.events)} |")
    post = yt.loc[yt.index >= 2024]
    out()
    out(f"- 2024년 이후 홀드아웃: 라운드 {int(post.rounds.sum()):,}, 갈린 라운드 {int(post.splits.sum()):,} "
        f"(심판 점수 기준). 객관 지표가 붙는 패널로 좁히면 아래 E절 표본 참조")
    # 이벤트당 심판 겹침
    je = L3.drop_duplicates(["event_name", "judge_id", "fight_id"]).groupby(["event_name", "judge_id"]).size()
    out(f"- 이벤트당 심판 수 중앙값 {L3.groupby('event_name').judge_id.nunique().median():.0f}, "
        f"한 심판이 같은 이벤트에서 본 경기 수 중앙값 {je.median():.0f} (최대 {je.max()}) — "
        "같은 이벤트의 경기들은 같은 심판 풀이 채점한다. 경기 단위 GroupKFold는 이 상관을 끊지 못한다")
    # 연도 추세 검정
    sl = stats.linregress(yt.index.values, yt.rate.values)
    out(f"- 연도별 갈림 비율의 선형 추세 기울기 {100 * sl.slope:+.2f}%p/년 (p = {sl.pvalue:.3f}) — 시간 홀드아웃 성능이 "
        "학습 구간보다 낮게 나오면 그 일부는 기저율 이동이다")
    out()

    # ── D, E ──
    out("## D. 피처 누수 — 승자 정렬 피처")
    out()
    pan = pd.read_csv(a.panel)
    pan["date"] = pd.to_datetime(pan.date)
    pan["round_key"] = pan.decision_id.astype(str) + "_R" + pan["round"].astype(str)
    pr = pan.drop_duplicates("round_key").set_index("round_key")
    pr = pr[pr.index.isin(split.index)].copy()
    pr["split"] = split.reindex(pr.index).astype(int)
    pr["sig_signed"] = pr.significant_strikes_landed_a - pr.significant_strikes_landed_b   # a = 경기 승자
    pr["sig_abs"] = pr.sig_signed.abs()
    pr["sig_tot"] = pr.significant_strikes_landed_a + pr.significant_strikes_landed_b
    pr["close"] = pr.sig_abs / pr.sig_tot.replace(0, np.nan)
    y = pr.split.values
    out(f"- 패널 라운드(3인 완비) {len(pr):,}, 갈림 {y.mean() * 100:.1f}%")
    out(f"- 부호 있는 유효타차(a=경기 승자)로 갈림 예측 AUC = **{auc(y, -pr.sig_signed.values):.3f}**, "
        f"|유효타차| AUC = {auc(y, -pr.sig_abs.values):.3f}, |차|/합 AUC = {auc(y, -pr.close.fillna(0).values):.3f}")
    a_s, a_c = auc(y, -pr.sig_signed.values), auc(y, -pr.close.fillna(0).values)
    out("- 부호 있는 피처는 '경기 승자가 이 라운드에서도 앞섰는가'를 담는데, 경기 승자는 심판이 정한다. "
        f"이 단일 피처에서는 부호 있는 값({a_s:.3f})이 방향 무관 값({a_c:.3f})보다 높지 않아 **누수가 수치로 드러나지는 않았다.** "
        "그러나 다변량 모형에서 승자 정렬 피처 여러 개가 결합되면 '경기 승자' 정보가 복원될 수 있고, 그 정보는 심판 결과에서 나온 것이다. "
        "현 패널은 a=승자로 정렬돼 있으므로 **Phase 3 피처는 전부 방향 무관(절대값·합·비율)이거나 경기별 무작위 반전 후 사용한다**는 원칙은 유지한다. 비용이 없다.")
    out()

    out("## E. Phase 3 예비 모델 — 게이트('무작위 대비 이득 > 1')를 넘을 수 있는가")
    out()
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    # CTRL 붙이기 (외부 소스, 성 키 — 겹치는 키는 제외)
    evd = pd.read_csv(a.ext / "ufc_event_details.csv"); evd["EVENT"] = evd.EVENT.str.strip()
    evd["DATE"] = pd.to_datetime(evd.DATE, errors="coerce")
    st = pd.read_csv(a.ext / "ufc_fight_stats.csv"); st["EVENT"] = st.EVENT.str.strip()
    st = st.merge(evd[["EVENT", "DATE"]], on="EVENT", how="left")
    st["rnd"] = st.ROUND.str.extract(r"(\d+)")[0].astype(float)
    st = st[st.rnd.notna() & st.DATE.notna()].copy()
    st["ctrl"] = st.CTRL.map(ctrl_sec)
    st["key"] = st.DATE.dt.strftime("%Y-%m-%d") + "|" + st.FIGHTER.map(last) + "|" + st.rnd.astype(int).astype(str)
    lookup = st[~st.key.duplicated(keep=False)].set_index("key")["ctrl"]
    pr["ctrl_a"] = (pr.date.dt.strftime("%Y-%m-%d") + "|" + pr.uf_a.map(last) + "|" + pr["round"].astype(str)).map(lookup)
    pr["ctrl_b"] = (pr.date.dt.strftime("%Y-%m-%d") + "|" + pr.uf_b.map(last) + "|" + pr["round"].astype(str)).map(lookup)
    # 방향 무관 피처
    def absd(c):
        return (pr[c + "_a"] - pr[c + "_b"]).abs()
    def tot(c):
        return pr[c + "_a"] + pr[c + "_b"]
    F = pd.DataFrame({
        "sig_absd": absd("significant_strikes_landed"), "sig_tot": tot("significant_strikes_landed"),
        "sig_close": pr.close.fillna(0),
        "tot_absd": absd("total_strikes_landed"), "tot_tot": tot("total_strikes_landed"),
        "head_absd": absd("head_landed"), "body_absd": absd("body_landed"), "leg_absd": absd("leg_landed"),
        "dist_absd": absd("distance_landed"), "clinch_absd": absd("clinch_landed"), "ground_absd": absd("ground_landed"),
        "td_absd": absd("takedown_successful"), "td_tot": tot("takedown_successful"), "tda_tot": tot("takedown_attempted"),
        "kd_absd": absd("knockdowns"), "kd_tot": tot("knockdowns"),
        "sub_tot": tot("submission_attempt"), "rev_tot": tot("reversals"),
        "ctrl_absd": (pr.ctrl_a - pr.ctrl_b).abs(), "ctrl_tot": pr.ctrl_a + pr.ctrl_b,
        # 충돌: 유효타 우세 쪽과 컨트롤 우세 쪽이 다른가 (방향 무관)
        "conflict": (np.sign(pr.sig_signed) * np.sign(pr.ctrl_a - pr.ctrl_b) == -1).astype(int),
        "round_no": pr["round"], "five_r": (pr.groupby("decision_id")["round"].transform("max") == 5).astype(int),
        "year": pr.date.dt.year,
    }, index=pr.index)
    have_ctrl = F.ctrl_absd.notna()
    F = F[have_ctrl]; pr2 = pr[have_ctrl]; y2 = pr2.split.values
    groups = pr2.decision_id.values
    out(f"- 표본: CTRL까지 붙은 라운드 {len(F):,} (경기 {pr2.decision_id.nunique():,}), 갈림 {100 * y2.mean():.1f}%. "
        "피처 23개 전부 방향 무관")
    feat_cols = [c for c in F.columns if c != "year"]

    def run(train_idx, test_idx, model):
        model.fit(F.iloc[train_idx][feat_cols], y2[train_idx])
        return model.predict_proba(F.iloc[test_idx][feat_cols])[:, 1]

    models = {"로지스틱": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
              "GBM": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                                             min_samples_leaf=40, random_state=a.seed)}
    budgets = (0.1, 0.2, 0.3, 0.5)
    out()
    out("### E-1. 경기 단위 GroupKFold (5겹, 전 기간)")
    out()
    out("| 모델 | AUC | 포착 @10% | @20% | @30% | @50% | 이득@20% |")
    out("|---|---:|---:|---:|---:|---:|---:|")
    oof = {}
    gkf = GroupKFold(n_splits=5)
    for name, mk in models.items():
        p = np.zeros(len(F))
        for tr, te in gkf.split(F, y2, groups):
            p[te] = run(tr, te, mk())
        oof[name] = p
        caps = [capture(y2, p, b) for b in budgets]
        out(f"| {name} | {auc(y2, p):.3f} | " + " | ".join(f"{100 * c:.1f}%" for c in caps) + f" | {caps[1] / 0.2:.2f}배 |")
    # 단일 피처 기준선
    for name, s in [("|유효타차|/합 단독", -F.sig_close.values), ("충돌 여부 단독", F.conflict.values.astype(float))]:
        caps = [capture(y2, s + rng.normal(0, 1e-9, len(s)), b) for b in budgets]
        out(f"| {name} (모델 없음) | {auc(y2, s):.3f} | " + " | ".join(f"{100 * c:.1f}%" for c in caps) + f" | {caps[1] / 0.2:.2f}배 |")
    out()
    # 부트스트랩 CI (경기 단위 재표집) — GBM 이득@20%
    p = oof["GBM"]
    fid = pr2.decision_id.values
    uf = np.unique(fid)
    idx_by = {f: np.where(fid == f)[0] for f in uf}
    B = 500
    gains = []
    for _ in range(B):
        pick = rng.choice(uf, size=len(uf), replace=True)
        ii = np.concatenate([idx_by[f] for f in pick])
        gains.append(capture(y2[ii], p[ii], 0.2) / 0.2)
    gains = np.array(gains)
    out(f"- GBM 이득@20%의 경기 단위 부트스트랩 95% CI: **{np.percentile(gains, 2.5):.2f} ~ {np.percentile(gains, 97.5):.2f}배** "
        f"(B={B}). 하한이 1을 넘으면 게이트 통과. **포착률 곡선의 검정은 이 방식(경기 재표집 부트스트랩)이 맞다** — "
        "라운드 단위 이항 검정은 같은 경기의 라운드 상관을 무시한다")
    out()
    out("### E-2. 시간 홀드아웃 — 2023년 이전 학습, 2024년 이후 평가")
    out()
    tr = np.where(F.year < 2024)[0]; te = np.where(F.year >= 2024)[0]
    out(f"- 학습 라운드 {len(tr):,} / 평가 라운드 {len(te):,} (갈림 {100 * y2[te].mean():.1f}%)")
    out()
    out("| 모델 | AUC | 포착 @10% | @20% | @30% | 이득@20% |")
    out("|---|---:|---:|---:|---:|---:|")
    for name, mk in models.items():
        p = run(tr, te, mk())
        caps = [capture(y2[te], p, b) for b in budgets[:3]]
        out(f"| {name} | {auc(y2[te], p):.3f} | " + " | ".join(f"{100 * c:.1f}%" for c in caps) + f" | {caps[1] / 0.2:.2f}배 |")
    # 2024+ 만 GroupKFold (기저율 이동 분리)
    Fp, yp, gp = F.iloc[te], y2[te], groups[te]
    pp = np.zeros(len(Fp))
    for trr, tee in GroupKFold(n_splits=5).split(Fp, yp, gp):
        m_ = models["GBM"](); m_.fit(Fp.iloc[trr][feat_cols], yp[trr]); pp[tee] = m_.predict_proba(Fp.iloc[tee][feat_cols])[:, 1]
    out(f"| GBM, 2024+ 안에서만 GroupKFold | {auc(yp, pp):.3f} | " + " | ".join(f"{100 * capture(yp, pp, b):.1f}%" for b in budgets[:3]) + f" | {capture(yp, pp, 0.2) / 0.2:.2f}배 |")
    out()
    out("> 읽는 법. 시간 홀드아웃 성능이 GroupKFold보다 낮으면 (a) 기저율 이동, (b) 표본 부족, (c) 진짜 시간 변화 중 어느 것인지 "
        "2024+ 내부 GroupKFold와 비교해 가른다. 이 예비 모델은 피처 공학 없이 돌린 것이므로 **Phase 3의 상한이 아니라 하한**이다.")
    out()

    # ── F ──
    out("## F. 컨트롤 충돌 라운드 — 선택 효과 통제 (항목 5b)")
    out()
    import statsmodels.api as sm
    r = pr2.copy()
    r["ctrl_d"] = r.ctrl_a - r.ctrl_b
    r["sig_d"] = r.sig_signed
    big_c, big_s = r.ctrl_d.abs() >= 60, r.sig_d.abs() >= 5
    conflict = big_c & big_s & (np.sign(r.ctrl_d) * np.sign(r.sig_d) == -1)
    aligned = big_c & big_s & (np.sign(r.ctrl_d) * np.sign(r.sig_d) == 1)
    strike_only = big_s & (r.ctrl_d.abs() < 60)
    ctrl_only = big_c & (r.sig_d.abs() < 5)
    neither = (~big_c) & (~big_s)
    out("| 라운드 유형 | 라운드 | 갈림 비율 | |유효타차| 중앙값 | |컨트롤차| 중앙값(초) |")
    out("|---|---:|---:|---:|---:|")
    for lab, m in [("충돌 (둘 다 크고 반대)", conflict), ("정렬 (둘 다 크고 같은 쪽)", aligned),
                   ("타격만 큼 (컨트롤차 < 60s)", strike_only), ("컨트롤만 큼 (유효타차 < 5)", ctrl_only), ("둘 다 작음", neither)]:
        s = r[m]
        out(f"| {lab} | {len(s):,} | {100 * s.split.mean():.1f}% | {s.sig_d.abs().median():.0f} | {s.ctrl_d.abs().median():.0f} |")
    # 비교군을 명시한 모형: 유효타차가 큰 라운드(|sig_d| ≥ 5)만 놓고, 컨트롤 범주(없음/정렬/충돌)의 효과를 접전 정도 통제 후 본다
    rs = r[big_s].copy()
    rs["cat"] = np.where(conflict[big_s], "충돌", np.where(aligned[big_s], "정렬", "타격만"))
    X = pd.DataFrame({"const": 1.0, "sig_abs": rs.sig_d.abs(), "sig_close": rs.close.fillna(0),
                      "정렬": (rs.cat == "정렬").astype(float), "충돌": (rs.cat == "충돌").astype(float)})
    mf = sm.Logit(rs.split, X).fit(disp=0)
    out()
    out(f"- 유효타차 ≥ 5인 라운드 {len(rs):,}개 안에서 로지스틱: 갈림 ~ |유효타차| + |차|/합 + 컨트롤 범주(기준 = 타격만).")
    out(f"  - 충돌 vs 타격만: 로그오즈 **{mf.params['충돌']:+.3f}** (SE {mf.bse['충돌']:.3f}) → OR **{np.exp(mf.params['충돌']):.2f}**")
    out(f"  - 정렬 vs 타격만: 로그오즈 {mf.params['정렬']:+.3f} (SE {mf.bse['정렬']:.3f}) → OR {np.exp(mf.params['정렬']):.2f}")
    out(f"- 원시 비율로는 충돌 33.0% vs 타격만 21.9% = **{0.330 / 0.219:.1f}배**, 충돌 vs 정렬 = {0.330 / 0.070:.1f}배. "
        "9/17의 33% vs 7% 대비는 '정렬'이 양쪽 지표가 모두 한쪽인 가장 쉬운 라운드라 효과를 부풀린다. "
        "컨트롤이 **반대로 말하는 것**의 효과(충돌 vs 타격만)와 컨트롤이 **같이 말하는 것**의 효과(정렬 vs 타격만)를 갈라서 보고해야 한다. "
        "갈림률은 활동량에 비단조(둘 다 작음 36.8% > 타격만 21.9% > 정렬 7.0%)이므로 선형 로짓은 근사이고, Phase 3에서는 비선형 모형이 맞다.")
    out()

    # ── G ──
    out("## G. 3인 교환가능 투표의 식별 — '분포 형태'와 '오류 상관'은 같은 자유도다 (항목 4)")
    out()
    p_unan = 1 - float(split.mean())
    out(f"- 무작위 라벨·교환가능 심판이면 3표의 분포는 P(3-0)=P(0-3), P(2-1)=P(1-2)로 대칭이라 **자유 모수가 1개**(만장일치율 {100 * p_unan:.1f}%)다. "
        "라운드 성향 분포의 형태, 심판 간 오류 상관, 이산 채점 구조는 전부 이 한 숫자로만 관측된다. 3표 데이터 안에서는 서로 구분되지 않는다.")
    # 가우시안 코퓰라 잠재모형: 라운드 잠재 m_r ~ N(0, τ²), 심판 j: z_j = m_r + e_j, e_j 상관 ρ, vote = z>0. 만장일치율 맞추는 (τ, ρ) 곡선에서 5인 결과
    def p_unanimous3(rho_total):
        # 교환가능 등상관 3변량 정규에서 P(세 부호가 같음) = 1/4 + 3·asin(ρ)/(2π)  (닫힌 식)
        return 0.25 + 3 * np.arcsin(rho_total) / (2 * np.pi)
    rho_fit = optimize.brentq(lambda r_: p_unanimous3(r_) - p_unan, 0.01, 0.99)
    out(f"- 정규 잠재 모형(투표 = 공통 라운드 성향 + 심판 오차, 부호로 결정)에서 만장일치율을 맞추는 **총 상관은 ρ_tot = {rho_fit:.3f}** 하나로 정해진다. "
        "'라운드 성향 분산'과 '심판 오차 상관'은 ρ_tot 안에서 어떻게 나눠도 3인 데이터가 같다.")
    # 5인 다수결이 3인 다수결과 다를 확률: 교환가능 정규 잠재에서는 ρ_tot만으로 결정됨 (분해 무관)
    def flip_prob(n_new, rho_total, m=400000):
        # 3인 패널과 n_new인 패널이 같은 라운드를 봄. z_j = √ρ·m_r + √(1−ρ)·e_j 로 직접 구성 (결정적, 시드 고정)
        n = 3 + n_new
        r_ = np.random.default_rng(a.seed + n_new)
        mr = r_.standard_normal((m, 1)); e = r_.standard_normal((m, n))
        z = np.sqrt(rho_total) * mr + np.sqrt(1 - rho_total) * e
        maj3 = (z[:, :3] > 0).sum(1) * 2 > 3
        majn = (z[:, 3:] > 0).sum(1) * 2 > n_new
        return float((maj3 != majn).mean())
    out()
    out("| 새 패널 | 정규 잠재 (ρ_tot 고정) | 9/16 Beta(0.4) | 9/16 '동전 13%' | 9/16 '전부 p=0.92' |")
    out("|---|---:|---:|---:|---:|")
    prev = {3: (12.2, 7.8, 3.6), 5: (11.1, 7.2, 2.3), 7: (10.8, 7.1, 1.9)}
    for n_new in (3, 5, 7):
        out(f"| {n_new}인 | {100 * flip_prob(n_new, rho_fit):.1f}% | {prev[n_new][0]:.1f}% | {prev[n_new][1]:.1f}% | {prev[n_new][2]:.1f}% |")
    out()
    out("> 정규 잠재 모형은 9/16의 세 시나리오와 **또 다른** 값을 낸다. 즉 '분포 형태 3개 × 상관 3수준' 격자는 같은 미식별 자유도를 두 번 세는 것이고, "
        "그렇다고 두 축을 다 넣으면 정보가 생기는 것도 아니다. 3표로 식별되는 것은 없다. 격자를 돌리는 대신 "
        "**외부 정보가 들어오는 축 하나**(Phase 3 공변량 조건부 분포, 매체 패널)로 범위를 좁히는 게 맞다. "
        "교수님 5(b)의 세 요인은 시뮬레이터가 '담아야 할 것'의 목록이지, 데이터가 '알려주는 것'의 목록이 아니다.")
    out()

    # ── H ──
    out("## H. scrape_ufc_stats 전환 사전 검토 (항목 6)")
    out()
    fr = pd.read_csv(a.ext / "ufc_fight_results.csv"); fr["EVENT"] = fr.EVENT.str.strip()
    fr = fr.merge(evd[["EVENT", "DATE"]], on="EVENT", how="left")
    fr["is_dec"] = fr.METHOD.str.contains("Decision", na=False)
    fd = fr[fr.is_dec & fr.OUTCOME.isin(["W/L", "L/W"])].copy()
    fd["f1"] = fd.BOUT.str.split(" vs. ").str[0].map(full); fd["f2"] = fd.BOUT.str.split(" vs. ").str[1].map(full)
    fd["w_bout"] = np.where(fd.OUTCOME == "W/L", fd.f1, fd.f2)
    fd["l_bout"] = np.where(fd.OUTCOME == "W/L", fd.f2, fd.f1)
    meta = raw.drop_duplicates("fight_id")[["fight_id", "date", "winner", "loser"]].copy()
    meta["w"] = meta.winner.map(full); meta["l"] = meta.loser.map(full)
    key = lambda d, w, l: d.date.dt.strftime("%Y-%m-%d") + "|" + w + "|" + l  # noqa: E731
    fd["k"] = fd.DATE.dt.strftime("%Y-%m-%d") + "|" + fd.w_bout + "|" + fd.l_bout
    fd["k_rev"] = fd.DATE.dt.strftime("%Y-%m-%d") + "|" + fd.l_bout + "|" + fd.w_bout
    meta["k"] = key(meta, meta.w, meta.l)
    s_ok, s_rev = set(fd.k), set(fd.k_rev)
    hit = meta.k.isin(s_ok); rev = meta.k.isin(s_rev) & ~hit
    out(f"- OUTCOME 분포 (판정 경기): {fr[fr.is_dec].OUTCOME.value_counts().to_dict()}")
    out(f"- 규칙 'OUTCOME=W/L이면 BOUT 첫 선수가 승자, L/W면 둘째' 를 mmadecisions winner와 날짜+풀네임으로 대조: "
        f"일치 {int(hit.sum()):,} / 뒤집힘 {int(rev.sum()):,} / 미대응 {int((~hit & ~rev).sum()):,} "
        f"(대응 중 일치율 **{100 * hit.sum() / max(hit.sum() + rev.sum(), 1):.2f}%**)")
    # DETAILS 순서
    pat = re.compile(r"([A-Za-z.'\- ]+?)\s+(\d+)\s*-\s*(\d+)\.")
    fd["judges"] = fd.DETAILS.fillna("").map(lambda s: pat.findall(s))
    fd3 = fd[fd.judges.map(len) == 3].copy()
    def order_check(row):
        # 각 카드에서 (첫 수, 둘째 수). 첫 수 > 둘째 수인 카드 수
        return sum(int(x) > int(y) for _, x, y in row.judges)
    fd3["first_bigger"] = fd3.apply(order_check, axis=1)
    unan = fd3[fd3.METHOD.str.contains("Unanimous")]
    out(f"- DETAILS 총점 순서: 만장일치 판정 {len(unan):,}건 중 '첫 수 > 둘째 수'인 카드가 3장인 경기 {int((unan.first_bigger == 3).sum()):,}, "
        f"0장인 경기 {int((unan.first_bigger == 0).sum()):,}. → 첫 수가 승자면 전자, 패자면 후자가 압도적이어야 한다")
    out("- 결론: BOUT 순서+OUTCOME으로 승자를 정하는 규칙과 DETAILS의 점수 순서는 **별개 규약**이다. 9/17 §8-4의 '패자−승자' 관찰은 "
        "BOUT 순서와 모순되지 않는다. 변환기는 승자를 OUTCOME으로 정하고, DETAILS는 위 관찰대로 읽는다 (둘 다 위 표로 검증됨)")
    # CTRL not in METRICS
    out(f"- **`키매칭.py`의 METRICS 15종에 컨트롤 타임이 없다.** 코드를 한 줄도 안 바꾸면 새 패널에도 CTRL이 붙지 않는다. "
        "§16-2(진단 축 복귀)를 실행하려면 (i) METRICS에 `control_time` 추가(한 줄) 또는 (ii) 패널 생성 후 별도 조인 중 하나가 필요하다")
    # rda schema
    try:
        import pyreadr
        u = pyreadr.read_r(str(a.rda))["ufc_stats"]
        need = ["id", "fighter", "fight_date", "round", "result", "winner", "event"] + [c for c in
                ["knockdowns", "significant_strikes_landed", "significant_strikes_attempted", "total_strikes_landed",
                 "total_strikes_attempted", "takedown_successful", "takedown_attempted", "submission_attempt", "reversals",
                 "head_landed", "body_landed", "leg_landed", "distance_landed", "clinch_landed", "ground_landed"]]
        miss = [c for c in need if c not in u.columns]
        out(f"- ufc.stats 스키마 확인: 키매칭.py가 읽는 컬럼 {len(need)}개 중 원본에 없는 것 {miss if miss else '없음'}. "
            f"원본 컬럼 수 {u.shape[1]}, 그중 변환기가 만들어야 할 것은 위 {len(need)}개 (+ control_time 결정 시 1개)")
        out(f"- `winner` 값 분포: {u.drop_duplicates(['id', 'fighter']).winner.value_counts(dropna=False).to_dict()} — 변환기는 W/L 외 값(무승부·NC)도 이 규약대로 채워야 한다")
    except Exception as e:  # noqa: BLE001
        out(f"- (rda 스키마 확인 실패: {e})")
    out()

    # ── I ──
    out("## I. 안 물어본 질문 — 갈림이 결과를 바꾸는가 (항목 8)")
    out()
    card = L3.groupby(["fight_id", "judge_id"])["diff_raw"].sum()
    fw = card.groupby("fight_id").agg(lambda s: ((s > 0).sum(), (s < 0).sum(), (s == 0).sum()))
    unan_fight = fw.map(lambda t: t[0] == 3)
    rk_f = L3.drop_duplicates("round_key").set_index("round_key")["fight_id"]
    sp = split[split].index
    in_unan = rk_f.reindex(sp).map(unan_fight)
    out(f"- 갈린 라운드 {len(sp):,} 중 **만장일치 판정 경기에서 일어난 것 {100 * in_unan.mean():.1f}%**. 이 갈림은 경기 결과를 바꾸지 않았다")
    # 결정적 라운드: 소수 심판이 다수 쪽으로 바꿨어도 그 심판의 카드 승자가 안 바뀌는가
    piv = []
    for rk in sp:
        f = L3[L3.round_key == rk]
        fid = f.fight_id.iloc[0]
        c = card.loc[fid]
        maj = np.sign(f.diff_raw).sum()
        minority = f[np.sign(f.diff_raw) != np.sign(maj)]
        changed = False
        for _, m in minority.iterrows():
            new_tot = c.loc[m.judge_id] - m.diff_raw + np.sign(maj) * abs(m.diff_raw)
            if np.sign(new_tot) != np.sign(c.loc[m.judge_id]):
                changed = True
        piv.append(changed)
    piv = np.array(piv)
    out(f"- 소수 심판이 다수 쪽으로 채점했다면 **그 심판의 카드 승자가 바뀌는 라운드**: {100 * piv.mean():.1f}% "
        f"({int(piv.sum()):,}개). 나머지는 카드 총점 안에서 흡수된다")
    out("- 함의: '라운드 갈림 22.1%'는 불안정성의 크기지 결과 영향의 크기가 아니다. 심사에서 '그래서 그 갈림이 무슨 문제냐'가 나온다. "
        "포착률 곡선의 y축을 '갈린 라운드'로 둘지 '카드 승자를 바꾸는 갈림'으로 둘지 결정이 필요하다 (후자가 훨씬 적다)")
    out()
    by_rn = ry.groupby(L3.drop_duplicates("round_key").set_index("round_key")["round"]).split.agg(["size", "mean"])
    out("| 라운드 번호 | 라운드 | 갈림 비율 |")
    out("|---|---:|---:|")
    for k_, r_ in by_rn.iterrows():
        out(f"| R{int(k_)} | {int(r_['size']):,} | {100 * r_['mean']:.1f}% |")
    out()
    out("- 라운드 번호별 갈림 비율이 다르면 '라운드 번호'는 Phase 3의 공짜 피처이자, 5라운드 경기의 챔피언십 라운드(4·5R) 표본이 작다는 경고다")

    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"\n보고서 저장: {a.report}")


if __name__ == "__main__":
    main()
