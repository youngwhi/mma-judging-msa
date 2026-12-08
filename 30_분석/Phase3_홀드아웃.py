#!/usr/bin/env python3
"""
Phase3_홀드아웃.py — 2024년 이후 시간 홀드아웃 평가 (의사결정_기록 §28-2 에 결과 전 고정)

무엇을: 2023년 이전 패널 라운드 전부로 사다리 1·2·3층을 학습해 2024년 이후 라운드를 **한 번** 평가한다.
       피처·격자·시드·포착률 정의는 Phase3_사다리.py 것을 그대로 불러 쓴다. 평가 자료로는 아무것도 고르지 않는다.
왜 따로: 사다리 스크립트의 --open-holdout 은 일부러 비워 두었다. 개봉 절차(확인 플래그, 개봉 기록, 코드 해시)를
        한 파일에 모아 '언제 무엇으로 열었는지'가 남게 한다.

    # 개봉 전 검산 (홀드아웃을 읽지 않는다): ≤2022 학습 → 2023 평가, 일반화_시기.md 2023년 행과 대조
    python 30_분석/Phase3_홀드아웃.py --data <dir1> <dir2> --panel 30_분석/출력/panel_judge_round.csv \
        --rehearsal 2023 --report 10_일자별/2026-11-29/Phase3_홀드아웃_검산2023.md
    # 개봉
    python 30_분석/Phase3_홀드아웃.py --data <dir1> <dir2> --panel 30_분석/출력/panel_judge_round.csv \
        --confirm-open --report 10_일자별/2026-11-29/Phase3_홀드아웃.md
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from Phase3_사다리 import B_BOOT, BUDGETS, CUTOFF_YEAR, GRID, L2_VARS, SEED, build, capture  # noqa: E402

LAYERS = ["1 단일 지표", "2 로지스틱", "3 부스팅"]
MAIN = "2 로지스틱"           # §28-1: 본 모델 (개봉 전 고정)
LOG = HERE / "출력" / "홀드아웃_개봉기록.md"
PRED = HERE / "출력" / "phase3_holdout_pred.csv"
OOF = HERE / "출력" / "phase3_oof_event.csv"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def fit_predict(F, meta, tr, te):
    """학습 구간(tr)으로 세 층을 맞추고 평가 구간(te) 점수를 낸다. 3층 설정은 tr 안에서만 고른다."""
    y = meta.y_split.values.astype(int)
    feat23 = [c for c in F.columns if c != "kd_any"]
    s = {"1 단일 지표": -F.sig_close.values[te]}
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(F[tr][L2_VARS], y[tr])
    s["2 로지스틱"] = lr.predict_proba(F[te][L2_VARS])[:, 1]
    Ftr, ytr, gtr = F[tr], y[tr], meta.event_id.values[tr]
    best, best_auc, table = None, -1, []
    for lr_, leaves in GRID:
        aucs = []
        for itr, ite in GroupKFold(3).split(Ftr, ytr, gtr):
            m = HistGradientBoostingClassifier(learning_rate=lr_, max_leaf_nodes=leaves, max_iter=200, min_samples_leaf=40, random_state=SEED)
            m.fit(Ftr.iloc[itr][feat23], ytr[itr])
            aucs.append(roc_auc_score(ytr[ite], m.predict_proba(Ftr.iloc[ite][feat23])[:, 1]))
        table.append((lr_, leaves, float(np.mean(aucs))))
        if np.mean(aucs) > best_auc:
            best_auc, best = float(np.mean(aucs)), (lr_, leaves)
    gb = HistGradientBoostingClassifier(learning_rate=best[0], max_leaf_nodes=best[1], max_iter=200, min_samples_leaf=40, random_state=SEED).fit(Ftr[feat23], ytr)
    s["3 부스팅"] = gb.predict_proba(F[te][feat23])[:, 1]
    coef = dict(zip(L2_VARS, lr[-1].coef_[0]))
    return s, best, table, coef


def evaluate(s, y, ev, rng):
    """포착률·차이·100라운드당 추가 포착과 이벤트 부트스트랩 구간."""
    n, npos = len(y), int(y.sum())
    uniq = np.unique(ev); ev_idx = {e: np.where(ev == e)[0] for e in uniq}
    pt = {ln: {b: capture(y, s[ln], b) for b in BUDGETS} for ln in LAYERS}
    boot_cap = {ln: {b: [] for b in BUDGETS} for ln in LAYERS}
    boot_hit = {ln: {b: [] for b in BUDGETS} for ln in LAYERS}       # 상위 k 중 포착 수 / k × 100
    for _ in range(B_BOOT):
        idx = np.concatenate([ev_idx[e] for e in rng.choice(uniq, size=len(uniq), replace=True)])
        yb = y[idx]; nb = len(idx)
        for ln in LAYERS:
            sb = s[ln][idx]
            for b in BUDGETS:
                c = capture(yb, sb, b); k = max(1, int(round(nb * b)))
                boot_cap[ln][b].append(c); boot_hit[ln][b].append(c * yb.sum() / k * 100)
    for ln in LAYERS:
        for b in BUDGETS:
            boot_cap[ln][b] = np.array(boot_cap[ln][b]); boot_hit[ln][b] = np.array(boot_hit[ln][b])
    return dict(n=n, npos=npos, pt=pt, cap=boot_cap, hit=boot_hit, n_events=len(uniq))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--rehearsal", type=int, default=None, help="검산: 이 연도를 평가 연도로 (CUTOFF 이전만). 홀드아웃을 읽지 않는다")
    ap.add_argument("--confirm-open", action="store_true", help="2024년 이후 홀드아웃을 연다 (§28-2)")
    a = ap.parse_args()
    if (a.rehearsal is None) == (not a.confirm_open):
        raise SystemExit("--rehearsal YEAR 또는 --confirm-open 중 정확히 하나를 줘야 한다.")
    F, meta = build(a.data, a.panel)
    yr = meta.year.values
    if a.rehearsal is not None:
        assert a.rehearsal < CUTOFF_YEAR, "검산 연도는 봉인 구간 밖이어야 한다"
        tr = yr <= a.rehearsal - 1; te = yr == a.rehearsal
        label = f"검산 — ≤{a.rehearsal - 1} 학습 → {a.rehearsal} 평가 (홀드아웃 미접근)"
    else:
        tr = yr < CUTOFF_YEAR; te = yr >= CUTOFF_YEAR
        label = f"{CUTOFF_YEAR}년 이후 시간 홀드아웃"
    assert not (tr & te).any()
    s, best, tune_table, coef = fit_predict(F, meta, tr, te)
    mt = meta[te]; ev = mt.event_id.values
    ys = {"갈림 전부": mt.y_split.values.astype(int), "결정적 갈림": mt.y_decisive.values.astype(int)}
    rng = np.random.default_rng(SEED)
    res = {k: evaluate(s, y, ev, rng) for k, y in ys.items()}
    y = ys["갈림 전부"]
    auc = {ln: roc_auc_score(y, s[ln]) for ln in LAYERS}

    # 개봉 기록
    hashes = {"Phase3_홀드아웃.py": sha(Path(__file__)), "Phase3_사다리.py": sha(HERE / "Phase3_사다리.py")}
    note = ""
    if a.confirm_open:
        now = f"{datetime.now():%Y-%m-%d %H:%M}"
        hs = ", ".join(f"{k} {v}" for k, v in hashes.items())
        if not LOG.exists():
            LOG.write_text("# 홀드아웃 개봉 기록 (§28-2)\n\n| 시각 | 구분 | 코드 해시 (SHA-256 앞 16자) |\n|---|---|---|\n"
                           f"| {now} | **최초 개봉** | {hs} |\n", encoding="utf-8")
            note = f"최초 개봉 {now}."
        else:
            first = [l for l in LOG.read_text(encoding="utf-8").splitlines() if "최초 개봉" in l][0]
            same = all(v in first for v in hashes.values())
            with LOG.open("a", encoding="utf-8") as f:
                f.write(f"| {now} | 재실행 ({'동일 코드' if same else '**코드 변경됨**'}) | {hs} |\n")
            note = f"재실행 {now} — 최초 개봉 때와 코드 해시 {'동일' if same else '**다름: 개봉 뒤 코드가 바뀌었다**'}."
        pd.DataFrame({**{ln: s[ln] for ln in LAYERS}, "fight_id": mt.fight_id.values, "event_id": ev, "year": mt.year.values,
                      "y_split": y, "y_decisive": ys["결정적 갈림"]}, index=mt.index).to_csv(PRED, encoding="utf-8-sig")

    L = []; o = L.append
    o(f"# Phase 3 — {label}")
    o(""); o(f"생성: `30_분석/Phase3_홀드아웃.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 시드 {SEED}. 명세와 판정 규칙은 의사결정_기록 §28-2 에 결과 전 고정. {note}")
    o("")
    o(f"학습 {int(tr.sum()):,}라운드 (이벤트 {meta[tr].event_id.nunique():,}) → 평가 **{int(te.sum()):,}라운드** (경기 {mt.fight_id.nunique():,}, 이벤트 {res['갈림 전부']['n_events']:,}, {int(mt.year.min())}~{int(mt.year.max())}년). "
      f"평가 구간 갈림 {int(y.sum()):,} ({100 * y.mean():.1f}%), 결정적 갈림 {int(ys['결정적 갈림'].sum()):,} ({100 * ys['결정적 갈림'].mean():.1f}%). 학습 구간 갈림 비율 {100 * meta[tr].y_split.mean():.1f}%.")
    o(""); o(f"3층 설정(학습 구간 안 이벤트 3겹으로 선택): 학습률 {best[0]}, 잎 {best[1]}. 본 모델은 **{MAIN}**(§28-1, 개봉 전 고정).")
    if a.confirm_open:
        o(""); o("**노출 이력**: 이 구간은 9/29·10/02 예비 평가(고정 설정 GBM)에 2회 쓰였다. 피처·격자 선택에는 쓰지 않았으나 '완전 미사용 홀드아웃'은 아니다.")
    for yname, r in res.items():
        n, npos = r["n"], r["npos"]
        o(""); o(f"## 세로축: {yname} (양성 {npos:,} / {n:,})")
        o(""); o("| 층 | " + " | ".join(f"예산 {int(b*100)}% 포착" for b in BUDGETS) + " | " + " | ".join(f"무작위 대비 @{int(b*100)}% (95%)" for b in BUDGETS) + " |")
        o("|---|" + "---:|" * (2 * len(BUDGETS)))
        o("| 0 무작위 | " + " | ".join(f"{100*b:.1f}%" for b in BUDGETS) + " | " + " | ".join("1.00배" for _ in BUDGETS) + " |")
        for ln in LAYERS:
            gains = []
            for b in BUDGETS:
                lo, hi = np.percentile(r["cap"][ln][b] / b, [2.5, 97.5])
                gains.append(f"{r['pt'][ln][b] / b:.2f}배 ({lo:.2f}~{hi:.2f})")
            o(f"| {ln} | " + " | ".join(f"{100 * r['pt'][ln][b]:.1f}%" for b in BUDGETS) + " | " + " | ".join(gains) + " |")
        o(""); o("| 비교 | 예산 | 포착률 차이 %p (95%) | 재검토 100라운드당 추가 포착 (95%) |")
        o("|---|---:|---:|---:|")
        for hi_, lo_ in (("2 로지스틱", "1 단일 지표"), ("3 부스팅", "1 단일 지표"), ("3 부스팅", "2 로지스틱")):
            for b in BUDGETS:
                d = r["pt"][hi_][b] - r["pt"][lo_][b]
                dl, dh = np.percentile(r["cap"][hi_][b] - r["cap"][lo_][b], [2.5, 97.5])
                k = max(1, int(round(n * b))); per = d * npos / k * 100
                pl, ph = np.percentile(r["hit"][hi_][b] - r["hit"][lo_][b], [2.5, 97.5])
                fl = "**" if dl > 0 else ""
                o(f"| {hi_} − {lo_} | {int(b*100)}% | {fl}{100*d:+.1f}{fl} ({100*dl:+.1f} ~ {100*dh:+.1f}) | {per:+.1f} ({pl:+.1f} ~ {ph:+.1f}) |")
        o(""); o("굵은 글씨 = 포착률 차이의 95% 구간이 0 을 넘음. 구간은 평가 구간의 이벤트 재표집 부트스트랩(B = 500).")
    # 판정 (§28-2 규칙을 그대로 적용)
    r = res["갈림 전부"]; b = 0.20
    o(""); o("## 판정 (§28-2 규칙, 예산 20%·갈림 전부)")
    o("")
    for ln in ("2 로지스틱", "3 부스팅"):
        d = r["pt"][ln][b] - r["pt"]["1 단일 지표"][b]
        dl, dh = np.percentile(r["cap"][ln][b] - r["cap"]["1 단일 지표"][b], [2.5, 97.5])
        gl, gh = np.percentile(r["cap"][ln][b] / b, [2.5, 97.5])
        v1 = "단일 지표 대비 이득이 새 시기에서 **확인됨**" if dl > 0 else "단일 지표 대비 이득이 새 시기에서 **확인되지 않음** (구간이 0 포함)"
        v2 = "무작위보다 **낫다**" if gl > 1 else "무작위 대비 이득 **확인되지 않음**"
        o(f"- {ln}{' (본 모델)' if ln == MAIN else ''}: 단일 지표 대비 {100*d:+.1f}%p ({100*dl:+.1f} ~ {100*dh:+.1f}) → {v1}. 무작위 대비 {r['pt'][ln][b]/b:.2f}배 ({gl:.2f}~{gh:.2f}) → {v2}.")
    gl, gh = np.percentile(r["cap"]["1 단일 지표"][b] / b, [2.5, 97.5])
    o(f"- 1 단일 지표: 무작위 대비 {r['pt']['1 단일 지표'][b]/b:.2f}배 ({gl:.2f}~{gh:.2f}).")
    o("- 이 결과로 모형·피처·기준·예산을 바꾸지 않는다(§28-2 d).")
    # AUC·Brier·보정, CV 대조
    o(""); o("## AUC · Brier · 보정 (갈림 전부)")
    base = y.mean() * (1 - y.mean())
    o(""); o("| 층 | AUC | Brier (기저율만 쓰면 {:.4f}) |".format(base)); o("|---|---:|---:|")
    for ln in LAYERS:
        o(f"| {ln} | {auc[ln]:.3f} | {'—' if ln == '1 단일 지표' else f'{brier_score_loss(y, s[ln]):.4f}'} |")
    for ln in ("2 로지스틱", "3 부스팅"):
        q = pd.qcut(s[ln], 10, labels=False, duplicates="drop")
        tab = pd.DataFrame({"p": s[ln], "y": y, "bin": q}).groupby("bin").agg(n=("y", "size"), pred=("p", "mean"), obs=("y", "mean"))
        o(""); o(f"### {ln} 10분위 — 평균 예측 {100*np.mean(s[ln]):.1f}%, 실제 {100*y.mean():.1f}%")
        o(""); o("| 10분위 | 라운드 | 평균 예측 확률 | 실제 갈림 비율 |"); o("|---|---:|---:|---:|")
        for b_, rr in tab.iterrows():
            o(f"| {int(b_) + 1} | {int(rr.n):,} | {100 * rr.pred:.1f}% | {100 * rr.obs:.1f}% |")
    if OOF.exists() and a.confirm_open:
        oof = pd.read_csv(OOF, index_col=0)
        yc = oof.y_split.values.astype(int); nc, npc = len(yc), int(yc.sum()); kc = int(round(nc * 0.2))
        o(""); o("## 교차검증(2023년 이전, OOF)과 나란히 — 예산 20%, 갈림 전부")
        o(""); o("| 층 | CV 포착률 | 홀드아웃 포착률 | CV AUC | 홀드아웃 AUC | CV 단일 대비 +/100 | 홀드아웃 단일 대비 +/100 |"); o("|---|---:|---:|---:|---:|---:|---:|")
        c1 = capture(yc, oof["1 단일 지표"].values, 0.2); h1 = r["pt"]["1 단일 지표"][0.2]; kh = max(1, int(round(r["n"] * 0.2)))
        for ln in LAYERS:
            cc = capture(yc, oof[ln].values, 0.2); hh = r["pt"][ln][0.2]
            o(f"| {ln} | {100*cc:.1f}% | {100*hh:.1f}% | {roc_auc_score(yc, oof[ln].values):.3f} | {auc[ln]:.3f} | {(cc-c1)*npc/kc*100:+.1f} | {(hh-h1)*r['npos']/kh*100:+.1f} |")
        o(""); o(f"CV 기저율 {100*yc.mean():.1f}%, 홀드아웃 기저율 {100*y.mean():.1f}%. 기저율이 다르면 같은 포착률이라도 100라운드당 포착 수가 달라진다.")
    o(""); o("## 로지스틱 계수 (표준화, 학습 구간 전체)")
    o(""); o("| 변수 | 계수 |"); o("|---|---:|")
    for k, v in coef.items():
        o(f"| {k} | {v:+.3f} |")
    o(""); o("3층 격자의 내부 AUC: " + ", ".join(f"({a_}, {b_}) {c_:.3f}" for a_, b_, c_ in tune_table))
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:14]) if a.rehearsal else "\n".join(L))


if __name__ == "__main__":
    main()
