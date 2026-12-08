"""
Phase3_사다리.py — 불일치 위험 예측: 기준선 사다리 4층 (의사결정_기록 §20-4, §21)

층:  0 무작위 / 1 단일 지표(접전도) / 2 로지스틱 5변수 / 3 부스팅(내부 튜닝)
목표: y_split = 승자 방향 2-1 갈림 (주),  y_decisive = 소수 심판 카드 승자가 바뀌는 갈림 (보조)
분할: 2023년 이전 라운드만. 외부 GroupKFold 5겹 (--scheme event | fight). 2024+ 는 봉인 (--open-holdout 없으면 계산 안 함)
보고: 예산 5/10/20% 포착률, 무작위 대비, 단일 지표 대비, 인접 층 차이의 이벤트 부트스트랩 95% 구간,
      예산별 재검토 100라운드당 추가 포착 수, 보정(신뢰도 10분위·Brier), 활동량 3분위별 해석

    python 30_분석/Phase3_사다리.py --data 20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --panel 30_분석/출력/panel_judge_round.csv --scheme event --out 10_일자별/2026-10-06
"""
from __future__ import annotations

import argparse
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mmadata as md  # noqa: E402

SEED = 20261006
BUDGETS = (0.05, 0.10, 0.20)
B_BOOT = 500
CUTOFF_YEAR = 2024          # 이 해부터 봉인
L2_VARS = ["sig_close", "sig_tot", "ctrl_absd", "round_no", "kd_any"]
GRID = [(lr, leaves) for lr in (0.03, 0.1, 0.3) for leaves in (7, 15, 31)]
LAYERS = ["0 무작위", "1 단일 지표", "2 로지스틱", "3 부스팅"]
WITH_GAM = False   # --with-gam: 2.5 스플라인 로지스틱(§25-3, 보강)
SPLINE_VARS = ["sig_close", "sig_tot", "ctrl_absd"]


def capture(y, s, frac):
    k = max(1, int(round(len(s) * frac)))
    idx = np.argsort(-s, kind="stable")[:k]
    return y[idx].sum() / max(y.sum(), 1)


def build(data_dirs, panel_path):
    raw = md.load(data_dirs)
    L3 = md.subset(raw, "L1", "L2", "L3")
    g = L3.groupby("round_key")["diff_raw"]
    sgn = g.agg(lambda s: set(np.sign(s).astype(int)))
    split = sgn.map(lambda t: (1 in t) and (-1 in t))
    # 결정적 갈림 (재검토2 §I 와 같은 반사실: 소수 심판이 같은 폭으로 다수 쪽에 채점)
    card = L3.groupby(["fight_id", "judge_id"])["diff_raw"].sum()
    piv = {}
    for rk in split[split].index:
        f = L3[L3.round_key == rk]
        c = card.loc[f.fight_id.iloc[0]]
        maj = np.sign(np.sign(f.diff_raw).sum())
        changed = False
        for _, m in f[np.sign(f.diff_raw) != maj].iterrows():
            new_tot = c.loc[m.judge_id] - m.diff_raw + maj * abs(m.diff_raw)
            if np.sign(new_tot) != np.sign(c.loc[m.judge_id]):
                changed = True
        piv[rk] = changed
    # 이벤트 id
    evmap = pd.concat([pd.read_csv(Path(d) / "decisions.csv")[["decision_id", "event_id"]] for d in data_dirs]).drop_duplicates("decision_id")
    evmap["decision_id"] = evmap.decision_id.astype(str)

    pan = pd.read_csv(panel_path)
    pan["date"] = pd.to_datetime(pan.date)
    pan["round_key"] = pan.decision_id.astype(str) + "_R" + pan["round"].astype(str)
    pr = pan.drop_duplicates("round_key").set_index("round_key")
    pr = pr[pr.index.isin(split.index)].copy()
    pr["y_split"] = split.reindex(pr.index).astype(int)
    pr["y_decisive"] = pd.Series(piv).reindex(pr.index).fillna(False).astype(int)
    pr["fight_id"] = pr.decision_id.astype(str)
    pr = pr.merge(evmap, left_on="fight_id", right_on="decision_id", how="left", suffixes=("", "_m"))
    pr.index = pan.drop_duplicates("round_key").set_index("round_key").index[pan.drop_duplicates("round_key").set_index("round_key").index.isin(split.index)]
    assert pr.event_id.notna().all()

    def absd(c): return (pr[c + "_a"] - pr[c + "_b"]).abs()
    def tot(c): return pr[c + "_a"] + pr[c + "_b"]
    sig_signed = pr.significant_strikes_landed_a - pr.significant_strikes_landed_b
    ctrl_d = pr.control_time_a - pr.control_time_b
    F = pd.DataFrame({
        "sig_absd": sig_signed.abs(), "sig_tot": tot("significant_strikes_landed"),
        "sig_close": (sig_signed.abs() / tot("significant_strikes_landed").replace(0, np.nan)).fillna(0),
        "tot_absd": absd("total_strikes_landed"), "tot_tot": tot("total_strikes_landed"),
        "head_absd": absd("head_landed"), "body_absd": absd("body_landed"), "leg_absd": absd("leg_landed"),
        "dist_absd": absd("distance_landed"), "clinch_absd": absd("clinch_landed"), "ground_absd": absd("ground_landed"),
        "td_absd": absd("takedown_successful"), "td_tot": tot("takedown_successful"), "tda_tot": tot("takedown_attempted"),
        "kd_absd": absd("knockdowns"), "kd_tot": tot("knockdowns"),
        "sub_tot": tot("submission_attempt"), "rev_tot": tot("reversals"),
        "ctrl_absd": ctrl_d.abs(), "ctrl_tot": pr.control_time_a + pr.control_time_b,
        "conflict": (np.sign(sig_signed) * np.sign(ctrl_d) == -1).astype(int),
        "round_no": pr["round"].astype(int),
        "five_r": (pr.groupby("fight_id")["round"].transform("max") == 5).astype(int),
    }, index=pr.index)
    F["kd_any"] = (F.kd_tot > 0).astype(int)
    # 민감도 목표변수 ① 팬 갈림: 팬 다수 비중 < 2/3 (심판 2-1 의 '셋 중 하나 반대'와 같은 문턱)
    fan = md.load_fan(data_dirs)
    wf, _ = md.attach_fan(raw, fan)
    lean = wf.drop_duplicates("round_key").set_index("round_key")["fan_lean"].reindex(pr.index)
    pr["y_fan"] = (np.maximum(lean, 1 - lean) < 2 / 3).astype(int)
    pr.loc[lean.isna(), "y_fan"] = np.nan
    # 민감도 목표변수 ② 외부 반대: 팬+매체 다수가 심판 승자와 반대인 경기의 라운드 (§22, 사후 추가) — 판정 유형 무관
    ext_path = Path("30_분석/출력/외부판정_경기.csv")
    if ext_path.exists():
        ext = pd.read_csv(ext_path, index_col=0)
        pr["y_ext"] = pr.fight_id.astype(int).map(ext.both_opp).values
    else:
        pr["y_ext"] = np.nan
    meta = pr[["fight_id", "event_id", "date", "y_split", "y_decisive", "y_fan", "y_ext"]].copy()
    meta["year"] = meta.date.dt.year
    return F, meta


def make_gam():
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    ct = ColumnTransformer([("spl", SplineTransformer(n_knots=5, degree=3, include_bias=False), SPLINE_VARS),
                            ("lin", StandardScaler(), [v for v in L2_VARS if v not in SPLINE_VARS])])
    return make_pipeline(ct, LogisticRegression(max_iter=5000, C=1.0))


def fit_layers(F, meta, scheme, seed, target="y_split"):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feat23 = [c for c in F.columns if c != "kd_any"]
    y = meta[target].values.astype(int)
    groups = (meta.event_id if scheme == "event" else meta.fight_id).values
    oof = pd.DataFrame(index=F.index)
    oof["1 단일 지표"] = -F.sig_close.values
    oof["2 로지스틱"] = np.nan
    if WITH_GAM:
        oof["2.5 스플라인"] = np.nan
    oof["3 부스팅"] = np.nan
    chosen = []
    for tr, te in GroupKFold(5).split(F, y, groups):
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        lr.fit(F.iloc[tr][L2_VARS], y[tr])
        oof.iloc[te, oof.columns.get_loc("2 로지스틱")] = lr.predict_proba(F.iloc[te][L2_VARS])[:, 1]
        if WITH_GAM:
            gam = make_gam()
            gam.fit(F.iloc[tr][L2_VARS], y[tr])
            oof.iloc[te, oof.columns.get_loc("2.5 스플라인")] = gam.predict_proba(F.iloc[te][L2_VARS])[:, 1]
        # 내부 튜닝 (학습 폴드 안, 이벤트 단위 3겹)
        Ftr, ytr, gtr = F.iloc[tr], y[tr], meta.event_id.values[tr]
        best, best_auc = None, -1
        for lr_, leaves in GRID:
            aucs = []
            for itr, ite in GroupKFold(3).split(Ftr, ytr, gtr):
                m = HistGradientBoostingClassifier(learning_rate=lr_, max_leaf_nodes=leaves, max_iter=200,
                                                   min_samples_leaf=40, random_state=seed)
                m.fit(Ftr.iloc[itr][feat23], ytr[itr])
                aucs.append(roc_auc_score(ytr[ite], m.predict_proba(Ftr.iloc[ite][feat23])[:, 1]))
            if np.mean(aucs) > best_auc:
                best_auc, best = np.mean(aucs), (lr_, leaves)
        chosen.append(best)
        m = HistGradientBoostingClassifier(learning_rate=best[0], max_leaf_nodes=best[1], max_iter=200,
                                           min_samples_leaf=40, random_state=seed)
        m.fit(Ftr[feat23], ytr)
        oof.iloc[te, oof.columns.get_loc("3 부스팅")] = m.predict_proba(F.iloc[te][feat23])[:, 1]
    return oof, chosen


def metrics(oof, meta, rng, target="y_split"):
    from sklearn.metrics import roc_auc_score, brier_score_loss
    names = {"y_split": "갈림 전부", "y_fan": "팬 갈림(다수 < 2/3)", "y_ext": "외부 반대 경기 라운드"}
    ys = {names[target]: meta[target].values.astype(int), "결정적 갈림": meta.y_decisive.values}
    if target != "y_split":
        ys["심판 갈림(교차 평가)"] = meta.y_split.values
    ev = meta.event_id.values
    uniq = np.unique(ev)
    ev_idx = {e: np.where(ev == e)[0] for e in uniq}
    n = len(meta)
    scores = {c: oof[c].values for c in oof.columns if c in LAYERS}

    def cap_all(y, s, idx=None):
        if idx is not None:
            y, s = y[idx], s[idx]
        return {b: capture(y, s, b) for b in BUDGETS}

    point = {}
    for yname, y in ys.items():
        point[yname] = {"0 무작위": {b: b for b in BUDGETS}}
        for ln, s in scores.items():
            point[yname][ln] = cap_all(y, s)
    main_name = list(ys.keys())[0]
    auc = {ln: roc_auc_score(ys[main_name], s) for ln, s in scores.items()}
    # 이벤트 부트스트랩
    boot = {yname: {ln: {b: [] for b in BUDGETS} for ln in LAYERS} for yname in ys}
    for _ in range(B_BOOT):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([ev_idx[e] for e in samp])
        for yname, y in ys.items():
            for b in BUDGETS:
                boot[yname]["0 무작위"][b].append(b)
            for ln, s in scores.items():
                c = cap_all(y, s, idx)
                for b in BUDGETS:
                    boot[yname][ln][b].append(c[b])
    for yname in ys:
        for ln in LAYERS:
            for b in BUDGETS:
                boot[yname][ln][b] = np.array(boot[yname][ln][b])
    # 보정
    calib = {}
    y = ys[main_name]
    for ln in [c for c in ("2 로지스틱", "2.5 스플라인", "3 부스팅") if c in scores]:
        p = scores[ln]
        q = pd.qcut(p, 10, labels=False, duplicates="drop")
        tab = pd.DataFrame({"p": p, "y": y, "bin": q}).groupby("bin").agg(n=("y", "size"), pred=("p", "mean"), obs=("y", "mean"))
        calib[ln] = (tab, brier_score_loss(y, p))
    return point, boot, auc, calib, ys


def write(point, boot, auc, calib, ys, meta, chosen, scheme, F, oof, out_dir, sealed, tag="", title_extra=""):
    L = []
    o = L.append
    o(f"# Phase 3 기준선 사다리 — 교차검증 결과 ({'이벤트' if scheme == 'event' else '경기'} 단위 GroupKFold 5겹){title_extra}")
    o("")
    o(f"생성: `30_분석/Phase3_사다리.py --scheme {scheme}`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 설계는 의사결정_기록 §20-4·§21 에 결과 전 고정.")
    o("")
    n = len(meta); npos = int(meta.y_split.sum()); ndec = int(meta.y_decisive.sum())
    main_name = list(ys.keys())[0]; nmain = int(ys[main_name].sum())
    o(f"표본: {CUTOFF_YEAR - 1}년 이전 3인 완비 패널 라운드 **{n:,}** (경기 {meta.fight_id.nunique():,}, 이벤트 {meta.event_id.nunique():,}, 연도 {int(meta.year.min())}~{int(meta.year.max())}), "
      f"학습 목표 '{main_name}' 양성 {nmain:,} ({100 * nmain / n:.1f}%), 심판 갈림 {npos:,} ({100 * npos / n:.1f}%), 결정적 갈림 {ndec:,} ({100 * ndec / n:.1f}%). "
      f"**{CUTOFF_YEAR}년 이후 {sealed:,}라운드는 봉인** (계산하지 않음).")
    o("")
    o(f"3층 내부 튜닝 선택(폴드별 학습률, 잎 수): {chosen}")
    o("")
    o("## 1. 포착률과 무작위 대비 이득 (OOF 예측)")
    o("")
    for yname in ys:
        o(f"### 세로축: {yname}")
        o("")
        o("| 층 | AUC | " + " | ".join(f"예산 {int(b*100)}% 포착" for b in BUDGETS) + " | " + " | ".join(f"무작위 대비 @{int(b*100)}%" for b in BUDGETS) + " |")
        o("|---|---:|" + "---:|" * (2 * len(BUDGETS)))
        for ln in LAYERS:
            a = f"{auc[ln]:.3f}" if ln in auc else "—"
            caps = [point[yname][ln][b] for b in BUDGETS]
            gains = []
            for b, c in zip(BUDGETS, caps):
                lo, hi = np.percentile(boot[yname][ln][b] / b, [2.5, 97.5])
                gains.append(f"{c / b:.2f}배" + (f" ({lo:.2f}~{hi:.2f})" if ln != "0 무작위" else ""))
            o(f"| {ln} | {a} | " + " | ".join(f"{100 * c:.1f}%" for c in caps) + " | " + " | ".join(gains) + " |")
        o("")
    o("괄호는 이벤트 재표집 부트스트랩(B=500) 95% 구간. AUC 는 학습 목표 기준(모든 세로축에 같은 점수를 씀).")
    o("")
    o("## 2. 단일 지표 대비, 인접 층 차이 (사전 고정 기준 ii·iii·iv)")
    o("")
    for yname in ys:
        o(f"### 세로축: {yname}")
        o("")
        o("| 비교 | 예산 | 포착률 차이 (%p) | 95% 구간 | 재검토 100라운드당 추가 포착 수 | 단일 지표 대비 배율 |")
        o("|---|---:|---:|---:|---:|---:|")
        y = ys[yname]; npos_y = int(y.sum())
        pairs = [("1 단일 지표", "0 무작위"), ("2 로지스틱", "1 단일 지표"), ("3 부스팅", "2 로지스틱"), ("3 부스팅", "1 단일 지표")]
        if WITH_GAM:
            pairs += [("2.5 스플라인", "2 로지스틱"), ("3 부스팅", "2.5 스플라인")]
        for hi_, lo_ in pairs:
            for b in BUDGETS:
                d = point[yname][hi_][b] - point[yname][lo_][b]
                dist = boot[yname][hi_][b] - boot[yname][lo_][b]
                lo, hi = np.percentile(dist, [2.5, 97.5])
                per100 = d * npos_y / (b * n) * 100
                ratio = point[yname][hi_][b] / max(point[yname]["1 단일 지표"][b], 1e-9)
                flag = "**" if lo > 0 else ""
                o(f"| {hi_} − {lo_} | {int(b*100)}% | {flag}{100 * d:+.1f}{flag} | {100 * lo:+.1f} ~ {100 * hi:+.1f} | {per100:+.1f} | {ratio:.2f}배 |")
        o("")
    o("굵은 글씨 = 95% 구간이 0을 넘음(인접 층 이득이 실제). '재검토 100라운드당 추가 포착 수' = 포착률 차이 × 양성 수 ÷ 재검토 라운드 수 × 100.")
    o("")
    o(f"## 3. 보정 — 예측 확률이 맞는가 ({main_name}, OOF)")
    o("")
    for ln, (tab, brier) in calib.items():
        o(f"### {ln} — Brier {brier:.4f} (기저율만 쓰면 {np.mean(ys[main_name]) * (1 - np.mean(ys[main_name])):.4f})")
        o("")
        o("| 10분위 | 라운드 | 평균 예측 확률 | 실제 갈림 비율 |")
        o("|---|---:|---:|---:|")
        for b_, r in tab.iterrows():
            o(f"| {int(b_) + 1} | {int(r.n):,} | {100 * r.pred:.1f}% | {100 * r.obs:.1f}% |")
        o("")
    o("## 4. 해석용 — 이득이 어디서 나오나 (활동량 3분위)")
    o("")
    from sklearn.metrics import roc_auc_score
    q = pd.qcut(F.sig_tot, 3, labels=["조용함(활동량 하위)", "중간", "활발함(상위)"])
    o("| 활동량 | 라운드 | 갈림 비율 | AUC 단일 지표 | AUC 로지스틱 | " + ("AUC 스플라인 | " if WITH_GAM else "") + "AUC 부스팅 | 예산 20% 선택분 중 비중: 단일 지표 → 부스팅 |")
    o("|---|---:|---:|---:|---:|" + ("---:|" if WITH_GAM else "") + "---:|---:|")
    y = ys[main_name]
    k = int(round(n * 0.2))
    sel1 = set(np.argsort(-oof["1 단일 지표"].values, kind="stable")[:k])
    sel3 = set(np.argsort(-oof["3 부스팅"].values, kind="stable")[:k])
    for lv in q.cat.categories:
        m = (q == lv).values
        idx = np.where(m)[0]
        a1 = roc_auc_score(y[m], oof["1 단일 지표"].values[m]); a2 = roc_auc_score(y[m], oof["2 로지스틱"].values[m]); a3 = roc_auc_score(y[m], oof["3 부스팅"].values[m])
        s1 = len(sel1 & set(idx)) / k; s3 = len(sel3 & set(idx)) / k
        ag = f"{roc_auc_score(y[m], oof['2.5 스플라인'].values[m]):.3f} | " if WITH_GAM else ""
        o(f"| {lv} | {m.sum():,} | {100 * y[m].mean():.1f}% | {a1:.3f} | {a2:.3f} | {ag}{a3:.3f} | {100 * s1:.0f}% → {100 * s3:.0f}% |")
    o("")
    o("## 5. 봉인 상태")
    o("")
    o(f"- {CUTOFF_YEAR}년 이후 홀드아웃 {sealed:,}라운드: **열지 않았다.** W04 7-3 자문으로 설계를 최종 고정한 뒤 `--open-holdout` 으로 한 번만 연다.")
    o("- 이 표의 어느 숫자도 홀드아웃을 보지 않았다. 3층 설정은 학습 폴드 내부에서만 골랐다.")
    path = Path(out_dir) / f"Phase3_결과표_{scheme}{tag}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def partial_effects(F, meta, target, out_dir, tag):
    """전체 학습 구간에 GAM 을 적합해 변수별 부분 효과(로짓)를 그린다 — 해석용 그림, 평가 아님."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["axes.unicode_minus"] = False
    gam = make_gam(); y = meta[target].values.astype(int); gam.fit(F[L2_VARS], y)
    med = F[L2_VARS].median()
    names = {"sig_close": "접전도 (|유효타차| ÷ 합)", "sig_tot": "활동량 (유효타 합)", "ctrl_absd": "컨트롤 격차 (초)"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=150)
    for ax, v in zip(axes, SPLINE_VARS):
        lo, hi = F[v].quantile([0.01, 0.99]); xs = np.linspace(lo, hi, 80)
        X = pd.DataFrame([med.values] * len(xs), columns=L2_VARS); X[v] = xs
        pr = gam.predict_proba(X)[:, 1]; logit = np.log(pr / (1 - pr))
        ax.plot(xs, logit, color="#4f9d69", linewidth=2)
        ax.set_xlabel(names[v]); ax.set_ylabel("갈림 로짓 (다른 변수는 중앙값)"); ax.grid(alpha=0.2)
        ax.set_title(f"갈림 비율로 환산: {100*pr.min():.0f}% ~ {100*pr.max():.0f}%", fontsize=9)
    fig.suptitle("2.5층 스플라인 로지스틱 — 변수별 부분 효과 (2023년 이전 전체 적합, 해석용)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / f"Phase3_부분효과{tag}.png", bbox_inches="tight", facecolor="white")


def plot(point, ys, oof, meta, scheme, out_dir, tag="", title_extra=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["axes.unicode_minus"] = False
    ys = dict(list(ys.items())[:2])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
    grid = np.linspace(0.01, 1.0, 100)
    cols = {"1 단일 지표": "#8a8f98", "2 로지스틱": "#2f6f8f", "2.5 스플라인": "#4f9d69", "3 부스팅": "#d9822b"}
    for ax, yname in zip(axes, ys):
        y = ys[yname]
        ax.plot(grid, grid, "--", color="#bbb", label="0 무작위")
        for ln in [c for c in ("1 단일 지표", "2 로지스틱", "2.5 스플라인", "3 부스팅") if c in oof.columns]:
            s = oof[ln].values
            ax.plot(grid, [capture(y, s, g) for g in grid], color=cols[ln], label=ln, linewidth=1.8)
        for b in BUDGETS:
            ax.axvline(b, color="#eee", linewidth=1)
        ax.set_xlabel("재검토 예산 (전체 라운드 중 비율)"); ax.set_ylabel("포착률")
        ax.set_title(f"세로축: {yname}", fontsize=11); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.2)
    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle(f"예산 대비 포착률 곡선 — {'이벤트' if scheme == 'event' else '경기'} 단위 교차검증, 2023년 이전{title_extra}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = Path(out_dir) / f"Phase3_포착률곡선_{scheme}{tag}.png"
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--scheme", choices=["event", "fight"], default="event")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--open-holdout", action="store_true", help="봉인 해제. 설계 최종 고정 후 한 번만.")
    ap.add_argument("--target", choices=["y_split", "y_fan", "y_ext"], default="y_split", help="민감도: 팬 갈림 / 외부 반대(사후 추가)")
    ap.add_argument("--since", type=int, default=None, help="민감도: 이 연도 이후만 (예: 2019 = 최근 5년)")
    ap.add_argument("--with-gam", action="store_true", help="§25-3 2.5층 스플라인 로지스틱 추가 (보강)")
    a = ap.parse_args()
    global WITH_GAM, LAYERS
    if a.with_gam:
        WITH_GAM = True
        LAYERS = ["0 무작위", "1 단일 지표", "2 로지스틱", "2.5 스플라인", "3 부스팅"]
    if a.open_holdout:
        raise SystemExit("홀드아웃 개봉은 아직 구현하지 않았다 — 설계 최종 고정(교수님 자문) 뒤에 추가한다.")
    rng = np.random.default_rng(SEED)
    F, meta = build(a.data, a.panel)
    sealed = int((meta.year >= CUTOFF_YEAR).sum())
    keep = (meta.year < CUTOFF_YEAR).values
    if a.since:
        keep &= (meta.year >= a.since).values
    keep &= meta[a.target].notna().values
    F, meta = F[keep], meta[keep]
    tag = ("" if a.target == "y_split" else f"_{a.target}") + (f"_since{a.since}" if a.since else "") + ("_gam" if a.with_gam else "")
    extra = ("" if a.target == "y_split" else f" — 민감도: 목표 {a.target}") + (f" — {a.since}년 이후" if a.since else "")
    print(f"학습 구간 라운드 {len(F):,} / 봉인 {sealed:,} / 목표 {a.target}", flush=True)
    oof, chosen = fit_layers(F, meta, a.scheme, SEED, a.target)
    print("층 적합 완료", flush=True)
    point, boot, auc, calib, ys = metrics(oof, meta, rng, a.target)
    a.out.mkdir(parents=True, exist_ok=True)
    oof.assign(**meta[["fight_id", "event_id", "year", "y_split", "y_decisive"]]).to_csv(
        Path("30_분석/출력") / f"phase3_oof_{a.scheme}{tag}.csv", index=True, encoding="utf-8-sig")
    p = write(point, boot, auc, calib, ys, meta, chosen, a.scheme, F, oof, a.out, sealed, tag, extra)
    fp = plot(point, ys, oof, meta, a.scheme, a.out, tag, extra)
    if a.with_gam:
        partial_effects(F, meta, a.target, a.out, tag)
    print("보고서:", p, "\n그림:", fp)


if __name__ == "__main__":
    main()
