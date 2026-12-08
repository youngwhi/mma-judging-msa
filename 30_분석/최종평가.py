#!/usr/bin/env python3
"""
최종평가.py — 주 모형(로지스틱)·비교 모형(부스팅)을 같은 평가 자료에서 한 번에 평가하는 최종 평가표
(의사결정_기록 §29-2 에 평가 기준을 먼저 고정한 뒤 실행. 지도교수 3차 피드백 1·2·3번 반영)

무엇을 하나
    이미 만들어 둔 예측값을 읽어 평가 지표만 계산한다. 모형을 다시 맞추지 않고, 상위 20% 를 고르는
    규칙도 11/29 평가와 같다. 바뀐 것은 보고 방식뿐이다.
      - 주 지표의 이름: '위험점수 상위 20%에서의 불일치 포착률'
      - 추가 포착 수의 분모 두 가지: 선정된 100라운드당 / 전체 100라운드당
      - 집계 방식: 평가 자료의 예측을 모두 합쳐 한 번 계산(겹별·이벤트별 평균이 아님)
      - 판정 문구: 95% 구간이 0 을 포함하면 '통계적으로 확정하지 못했다'. '차이 없음'은 쓰지 않는다
      - 상위 20% 경계의 동점 진단(동점을 비례 배분했을 때의 기대 포착률)
      - 로지스틱 계수와 불확실성(이벤트 군집 강건 표준오차) — '관계 설명'용 (--data, --panel 을 줄 때)

입력
    30_분석/출력/phase3_oof_event.csv     교차검증(2014~2023) 평가용 예측 — Phase3_사다리.py (10/06)
    30_분석/출력/phase3_holdout_pred.csv  시기 분리 평가(2024-01~2026-09) 예측 — Phase3_홀드아웃.py (11/29, 1회)
출력
    보고서(--report), 30_분석/출력/logit_coef.csv (로지스틱 계수·군집 강건 구간 — --data, --panel 을 줄 때)

    python 30_분석/최종평가.py --report 10_일자별/2026-12-07/최종평가.md \
        --data 20_원본보관/데이터원본/mmadecisions_2014-2024 20_원본보관/데이터원본/mmadecisions_2025-2026 \
        --panel 30_분석/출력/panel_judge_round.csv
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# ── §29-2 에 고정한 평가 기준 (결과를 보고 바꾸지 않는다) ─────────────────────────
SEED = 20261006            # 10/06 교차검증·11/29 평가와 같은 시드 → 같은 재표집
B_BOOT = 500
TOP = 0.20                 # 주 지표: 위험점수 상위 20%
BUDGETS = (0.05, 0.10, 0.20)
MAIN, COMP, BASE = "2 로지스틱", "3 부스팅", "1 단일 지표"
LAYERS = [BASE, MAIN, COMP]
ROLE = {BASE: "단일 지표 (기준선)", MAIN: "로지스틱 (주 모형)", COMP: "부스팅 (비교 모형)"}
PAIRS = [(MAIN, BASE), (COMP, BASE), (COMP, MAIN)]       # 첫 줄이 주 비교
SETS = {
    "cv": ("교차검증 (2014~2023, 이벤트 단위 5겹 평가용 예측)", "phase3_oof_event.csv"),
    "ho": ("예비 분석 노출 이력이 있는 시기 분리 최종 평가 (2024-01~2026-09)", "phase3_holdout_pred.csv"),
}


def k_of(n, b):
    return max(1, int(round(n * b)))


def capture(y, s, b):
    """상위 k 라운드 중 갈린 라운드 / 전체 갈린 라운드. 점수 내림차순, 동점은 행 순서(안정 정렬). 11/29 와 같은 규칙."""
    k = k_of(len(s), b)
    idx = np.argsort(-s, kind="stable")[:k]
    return y[idx].sum() / max(y.sum(), 1)


def tie_report(y, s, b):
    """상위 k 경계에 걸린 동점의 크기와, 동점을 비례 배분했을 때의 기대 포착률."""
    k = k_of(len(s), b)
    thr = np.sort(s)[::-1][k - 1]
    above = s > thr; tied = s == thr
    n_above, n_tied = int(above.sum()), int(tied.sum())
    take = k - n_above                                   # 동점 중 상위 k 에 들어가는 수
    exp_hits = y[above].sum() + (take / n_tied) * y[tied].sum()
    return dict(n_tied=n_tied, take=take, exp_cap=exp_hits / max(y.sum(), 1))


def evaluate(d, rng):
    y = d.y_split.values.astype(int); ev = d.event_id.values
    s = {ln: d[ln].values.astype(float) for ln in LAYERS}
    n, npos = len(y), int(y.sum())
    uniq = np.unique(ev); ev_idx = {e: np.where(ev == e)[0] for e in uniq}
    pt = {ln: {b: capture(y, s[ln], b) for b in BUDGETS} for ln in LAYERS}
    bc = {ln: {b: [] for b in BUDGETS} for ln in LAYERS}       # 포착률
    bsel = {ln: {b: [] for b in BUDGETS} for ln in LAYERS}     # 선정 100라운드당 발견 수
    ball = {ln: {b: [] for b in BUDGETS} for ln in LAYERS}     # 전체 100라운드당 발견 수
    bauc = {ln: [] for ln in (MAIN, COMP)}
    for _ in range(B_BOOT):                                   # 10/06·11/29 와 같은 순서로 난수를 쓴다
        idx = np.concatenate([ev_idx[e] for e in rng.choice(uniq, size=len(uniq), replace=True)])
        yb = y[idx]; nb = len(idx); pb = yb.sum()
        for ln in LAYERS:
            for b in BUDGETS:
                c = capture(yb, s[ln][idx], b)
                bc[ln][b].append(c); bsel[ln][b].append(c * pb / k_of(nb, b) * 100); ball[ln][b].append(c * pb / nb * 100)
        if 0 < pb < nb:
            for ln in (MAIN, COMP):
                bauc[ln].append(roc_auc_score(yb, s[ln][idx]))
    arr = lambda dd: {ln: {b: np.array(v) for b, v in x.items()} for ln, x in dd.items()}
    return dict(n=n, npos=npos, rate=y.mean(), n_events=len(uniq), years=(int(d.year.min()), int(d.year.max())),
                pt=pt, bc=arr(bc), bsel=arr(bsel), ball=arr(ball),
                bauc={ln: np.array(v) for ln, v in bauc.items()},
                auc={ln: roc_auc_score(y, s[ln]) for ln in LAYERS},
                brier={ln: brier_score_loss(y, s[ln]) for ln in (MAIN, COMP)},
                ties={ln: tie_report(y, s[ln], TOP) for ln in LAYERS}, y=y, s=s)


def verdict(lo, hi):
    if lo > 0:
        return "추가 이득이 **관측되었다** (95% 구간이 0 을 넘음)"
    if hi < 0:
        return "오히려 **낮았다** (95% 구간이 0 아래)"
    return "추가 이득을 **통계적으로 확정하지 못했다** (95% 구간이 0 을 포함)"


def logit_coef(data_dirs, panel):
    """관계 설명: 주 모형 변수 5개의 표준화 계수, 이벤트 군집 강건 95% 구간 (2014~2023 학습 구간 전체)."""
    import statsmodels.api as sm
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from Phase3_사다리 import CUTOFF_YEAR, L2_VARS, build
    F, meta = build(data_dirs, panel)
    keep = (meta.year < CUTOFF_YEAR).values
    X = F[keep][L2_VARS]; y = meta[keep].y_split.values.astype(int); g = pd.factorize(meta[keep].event_id)[0]
    Z = pd.DataFrame(StandardScaler().fit_transform(X), columns=L2_VARS, index=X.index)
    res = sm.Logit(y, sm.add_constant(Z)).fit(disp=0, cov_type="cluster", cov_kwds={"groups": g})
    sk = LogisticRegression(max_iter=2000, C=1.0).fit(Z, y)          # 예측에 쓴 것과 같은 설정(L2, C=1)
    ci = res.conf_int()
    rows = [(v, res.params[v], ci.loc[v, 0], ci.loc[v, 1], res.pvalues[v], sk.coef_[0][i], X[v].std()) for i, v in enumerate(L2_VARS)]
    return rows, int(keep.sum()), len(np.unique(g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=HERE / "출력")
    ap.add_argument("--data", nargs="+", type=Path, default=None)
    ap.add_argument("--panel", type=Path, default=None)
    a = ap.parse_args()

    res, sha = {}, {}
    for key, (label, fname) in SETS.items():
        p = a.out_dir / fname
        d = pd.read_csv(p, index_col=0, encoding="utf-8-sig")
        sha[key] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        res[key] = evaluate(d, np.random.default_rng(SEED))
    assert not set(pd.read_csv(a.out_dir / SETS["cv"][1], index_col=0, encoding="utf-8-sig").index) & \
        set(pd.read_csv(a.out_dir / SETS["ho"][1], index_col=0, encoding="utf-8-sig").index), "두 평가 자료의 라운드가 겹친다"

    L = []; o = L.append
    o("# 최종 평가 — 위험점수 상위 20%에서의 불일치 포착률, 주 모형 로지스틱 · 비교 모형 부스팅")
    o("")
    o(f"생성: `30_분석/최종평가.py`, {datetime.now():%Y-%m-%d %H:%M}. 손으로 옮긴 숫자 없음. 평가 기준은 의사결정_기록 §29-2 에 먼저 고정. "
      f"모형을 다시 맞추지 않고 저장된 예측값만 읽는다(교차검증 `phase3_oof_event.csv` {sha['cv']}, 시기 분리 `phase3_holdout_pred.csv` {sha['ho']} — SHA-256 앞 16자). "
      f"두 자료의 라운드 겹침 0 (검사함).")
    o("")
    o("## 0. 정의")
    o("")
    o("- **위험점수 상위 20%에서의 불일치 포착률** = (점수 상위 k 라운드 중 심판이 갈린 라운드 수) ÷ (평가 자료의 갈린 라운드 수), k = round(0.2 × 평가 라운드 수). "
      "점수 내림차순, 동점은 파일의 행 순서. 불일치가 높은 점수 구간에 얼마나 몰리는지를 보는 지표이며, 인과적 설명력이나 실제 재검토 효과를 뜻하지 않는다.")
    o("- **추가 포착 수** = 포착률 차이 × 갈린 라운드 수 ÷ (분모) × 100. 분모가 k 이면 **선정된 100라운드당**, 평가 라운드 수 n 이면 **전체 100라운드당**.")
    o("- **집계**: 평가 자료의 예측을 모두 합쳐 한 번 계산한다. 교차검증은 5겹의 평가용 예측을 합친 행 전체에서 한 번 계산했고, 겹별·이벤트별 지표를 평균하지 않았다.")
    o(f"- **불확실성**: 평가 자료의 이벤트를 재표집하는 부트스트랩 B = {B_BOOT}, 시드 {SEED}. 한 라운드의 심판 3표는 한 사례(라운드)로 센다.")
    o("- **판정 문구**: 95% 구간이 0 을 넘으면 '관측되었다', 0 보다 아래면 '낮았다', 0 을 포함하면 '통계적으로 확정하지 못했다'. 구간이 0 을 포함하는 것은 두 방법이 같다는 증거가 아니다.")
    o("")
    o("## 1. 자료")
    o("")
    o("| 평가 자료 | 라운드 n | 갈린 라운드 | 갈림 비율 | 이벤트 | 상위 20% k | 예측을 만든 코드 |")
    o("|---|---:|---:|---:|---:|---:|---|")
    src = {"cv": "`Phase3_사다리.py --scheme event` (10/06)", "ho": "`Phase3_홀드아웃.py --confirm-open` (11/29, 1회 — `홀드아웃_개봉기록.md`)"}
    for key, r in res.items():
        o(f"| {SETS[key][0]} | {r['n']:,} | {r['npos']:,} | {100*r['rate']:.1f}% | {r['n_events']} | {k_of(r['n'], TOP):,} | {src[key]} |")
    o("")
    o("시기 분리 자료는 9/29·10/02 예비 평가(고정 설정 부스팅)에 두 번 쓰였고, 2014~2026 전 기간을 쓰는 진단 분석에도 들어 있다(`자료사용_이력.md`). 완전한 미사용 홀드아웃이 아니다.")
    for key, r in res.items():
        o("")
        o(f"## 2{'.1' if key == 'cv' else '.2'}. {SETS[key][0]}")
        o("")
        o("| 모형 | AUC | 상위 5% | 상위 10% | **상위 20%** | 무작위 대비 @20% (95%) | 선정 100라운드당 발견 @20% | 전체 100라운드당 발견 @20% |")
        o("|---|---:|---:|---:|---:|---:|---:|---:|")
        k = k_of(r["n"], TOP)
        o(f"| 0 무작위 | — | 5.0% | 10.0% | 20.0% | 1.00 | {100*r['npos']*0.2/k:.2f} | {100*r['rate']*0.2:.2f} |")
        for ln in LAYERS:
            c = r["pt"][ln][TOP]; lo, hi = np.percentile(r["bc"][ln][TOP] / TOP, [2.5, 97.5])
            o(f"| {ROLE[ln]} | {r['auc'][ln]:.3f} | " + " | ".join(f"{100*r['pt'][ln][b]:.1f}%" for b in BUDGETS[:2])
              + f" | **{100*c:.1f}%** | {c/TOP:.2f} ({lo:.2f}~{hi:.2f}) | {c*r['npos']/k*100:.2f} | {c*r['npos']/r['n']*100:.2f} |")
        o("")
        o("| 비교 (상위 20%) | 포착률 차이 %p (95%) | 선정 100라운드당 추가 발견 (95%) | 전체 100라운드당 추가 발견 (95%) | 판정 |")
        o("|---|---:|---:|---:|---|")
        for hi_, lo_ in PAIRS:
            dd = r["pt"][hi_][TOP] - r["pt"][lo_][TOP]
            q = lambda arr_: np.percentile(arr_[hi_][TOP] - arr_[lo_][TOP], [2.5, 97.5])
            cl, ch = q(r["bc"]); sl, sh = q(r["bsel"]); al, ah = q(r["ball"])
            tag = " (주 비교)" if (hi_, lo_) == PAIRS[0] else ""
            o(f"| {ROLE[hi_].split(' (')[0]} − {ROLE[lo_].split(' (')[0]}{tag} | {100*dd:+.1f} ({100*cl:+.1f} ~ {100*ch:+.1f}) | "
              f"{dd*r['npos']/k*100:+.2f} ({sl:+.2f} ~ {sh:+.2f}) | {dd*r['npos']/r['n']*100:+.2f} ({al:+.2f} ~ {ah:+.2f}) | {verdict(cl, ch)} |")
        dauc = r["auc"][COMP] - r["auc"][MAIN]; la, ha = np.percentile(r["bauc"][COMP] - r["bauc"][MAIN], [2.5, 97.5])
        o("")
        o(f"전체 순위 구분력(AUC): 부스팅 − 로지스틱 = {dauc:+.3f} (95% {la:+.3f} ~ {ha:+.3f}). "
          f"Brier: 로지스틱 {r['brier'][MAIN]:.4f}, 부스팅 {r['brier'][COMP]:.4f} (기저율만 쓰면 {r['rate']*(1-r['rate']):.4f}). "
          "상위 20% 포착과 AUC 는 서로 다른 성능이다.")
        o("")
        o("상위 20% 경계의 동점: " + "; ".join(
            f"{ROLE[ln].split(' (')[0]} — 경계 점수와 같은 라운드 {r['ties'][ln]['n_tied']:,}개 중 {r['ties'][ln]['take']:,}개 포함, "
            f"동점 비례 배분 시 기대 포착률 {100*r['ties'][ln]['exp_cap']:.1f}% (보고값 {100*r['pt'][ln][TOP]:.1f}%)" for ln in LAYERS) + ".")
    # 판정 요약 — 사전에 정한 주 지표 우선
    o("")
    o("## 3. 판정 (§29-2: 주 지표 = 상위 20% 포착률의 단일 지표 대비 차이, 주 모형 = 로지스틱)")
    o("")
    for key, r in res.items():
        parts = []
        for hi_, lo_ in PAIRS:
            dd = r["pt"][hi_][TOP] - r["pt"][lo_][TOP]; cl, ch = np.percentile(r["bc"][hi_][TOP] - r["bc"][lo_][TOP], [2.5, 97.5])
            parts.append(f"{ROLE[hi_].split(' (')[0]} − {ROLE[lo_].split(' (')[0]} {100*dd:+.1f}%p ({100*cl:+.1f} ~ {100*ch:+.1f}): {verdict(cl, ch)}")
        o(f"- **{SETS[key][0]}** — " + " / ".join(parts) + ".")
    o("- 이 판정으로 주 모형·변수·선정 규칙을 바꾸지 않는다. 11/29 에 결과를 본 뒤 했던 최종 모형 변경(부스팅)은 철회했고, 그 뒤의 다중성 점검(`홀드아웃_다중성.md`)과 표본 가늠(`추가검증_표본가늠.md`)은 **추가 탐색**으로 구분한다.")
    # 교차검증 표와 대조
    o("")
    o("## 4. 기존 표와의 대조 (같은 예측·같은 시드 → 같아야 함)")
    o("")
    chk = [("교차검증 로지스틱 상위 20% 포착률", res["cv"]["pt"][MAIN][TOP], "Phase3_결과표_event.md: 34.5%"),
           ("교차검증 로지스틱 − 단일 95% 하한", np.percentile(res["cv"]["bc"][MAIN][TOP] - res["cv"]["bc"][BASE][TOP], 2.5), "+2.7"),
           ("시기 분리 부스팅 − 단일 95% 하한", np.percentile(res["ho"]["bc"][COMP][TOP] - res["ho"]["bc"][BASE][TOP], 2.5), "Phase3_홀드아웃.md: +1.1"),
           ("시기 분리 로지스틱 − 단일 95% 상한", np.percentile(res["ho"]["bc"][MAIN][TOP] - res["ho"]["bc"][BASE][TOP], 97.5), "+5.2")]
    o("| 항목 | 이번 계산 | 기존 문서 |"); o("|---|---:|---|")
    for nm, v, ref in chk:
        o(f"| {nm} | {100*v:.1f}% | {ref} |" if "포착률" in nm else f"| {nm} | {100*v:+.1f}%p | {ref} |")
    # 관계 설명
    if a.data and a.panel:
        rows, nfit, nev = logit_coef(a.data, a.panel)
        pd.DataFrame(rows, columns=["변수", "계수", "하한", "상한", "p", "예측모형_계수", "1SD"]).to_csv(
            a.out_dir / "logit_coef.csv", index=False, encoding="utf-8-sig")          # 대시보드·그림용
        o("")
        o("## 5. 관계 설명 — 주 모형(로지스틱)의 계수와 불확실성")
        o("")
        o(f"2014~2023 학습 구간 전체 {nfit:,}라운드, 변수 표준화. 95% 구간은 이벤트({nev}개) 군집 강건 표준오차. "
          "예측에 쓴 모형은 L2 규제(C = 1)이므로 그 계수도 나란히 적는다(차이가 작아야 한다). 계수는 조건부 연관이며 심판이 실제로 부여하는 채점 가중치나 인과 효과가 아니다.")
        o("")
        o("| 변수 | 뜻 | 1 SD | 계수 (로짓, 1 SD 당) | 95% 구간 | 승산비 | p | 예측 모형 계수 |")
        o("|---|---|---:|---:|---|---:|---:|---:|")
        mean = {"sig_close": "유효타 격차 비율: 유효타 차 절댓값 ÷ 합 (클수록 일방적, 작을수록 접전)", "sig_tot": "활동량: 두 선수 유효타 합",
                "ctrl_absd": "컨트롤 시간 격차 (초)", "round_no": "라운드 번호", "kd_any": "넉다운 발생 (0/1)"}
        for v, b, lo, hi, p, skb, sd in rows:
            o(f"| {v} | {mean.get(v, '')} | {sd:.3g} | {b:+.3f} | {lo:+.3f} ~ {hi:+.3f} | {np.exp(b):.2f} | {p:.3g} | {skb:+.3f} |")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
