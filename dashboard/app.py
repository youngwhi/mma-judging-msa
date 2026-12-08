"""
MMA 심판 판정 — 불일치 진단·설명 대시보드 (Streamlit)

이 저장소의 공개 가공 자료만 읽는다(원자료 없이 돈다).
    40_산출물/검토용_2026-10/labels_L3_rounds.csv   라운드별 갈림 여부 (8,972)
    30_분석/출력/phase3_oof_event.csv              교차검증 평가용 예측 (2014~2023)
    30_분석/출력/phase3_holdout_pred.csv           시기 분리 평가 예측 (2024-01~2026-09)
    30_분석/출력/logit_coef.csv                    주 모형 계수 (있으면)
    30_분석/출력/동기사례_6740.csv                  동기 사례 경기 (있으면)

실행:  streamlit run dashboard/app.py
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import optimize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "30_분석" / "출력"
LABELS = ROOT / "40_산출물" / "검토용_2026-10" / "labels_L3_rounds.csv"
SETS = {"시기 분리 평가 (2024-01~2026-09)": "phase3_holdout_pred.csv", "교차검증 (2014~2023)": "phase3_oof_event.csv"}
MODELS = {"1 단일 지표": "단일 지표 (기준선)", "2 로지스틱": "로지스틱 (주 모형)", "3 부스팅": "부스팅 (비교 모형)"}
COLORS = {"무작위": "#9c9c9c", "단일 지표 (기준선)": "#666666", "로지스틱 (주 모형)": "#257de0", "부스팅 (비교 모형)": "#f47230"}
SEED = 20261006

st.set_page_config(page_title="MMA 판정 불일치 대시보드", layout="wide")


# ── 자료 ─────────────────────────────────────────────────────────────────────
@st.cache_data
def load_pred(fname: str) -> pd.DataFrame:
    return pd.read_csv(OUT / fname, index_col=0, encoding="utf-8-sig")


@st.cache_data
def load_labels() -> pd.DataFrame | None:
    return pd.read_csv(LABELS) if LABELS.exists() else None


def k_of(n, b):
    return max(1, int(round(n * b)))


def capture(y, s, b):
    """위험점수 상위 b 비율 안에 든 갈린 라운드 / 전체 갈린 라운드. 동점은 파일 순서(분석 코드와 같은 규칙)."""
    idx = np.argsort(-s, kind="stable")[:k_of(len(s), b)]
    return y[idx].sum() / max(y.sum(), 1)


@st.cache_data
def curve(fname: str, target: str) -> pd.DataFrame:
    d = load_pred(fname); y = d[target].values.astype(int)
    grid = np.round(np.arange(0.01, 1.0001, 0.01), 2)
    rows = [{"상위 비율": g, "모형": "무작위", "포착률": g} for g in grid]
    for col, nm in MODELS.items():
        s = d[col].values.astype(float)
        rows += [{"상위 비율": g, "모형": nm, "포착률": capture(y, s, g)} for g in grid]
    return pd.DataFrame(rows)


@st.cache_data
def boot_ci(fname: str, target: str, b: float, B: int = 200):
    """이벤트 재표집 부트스트랩 95% 구간 — 포착률과 단일 지표 대비 차이."""
    d = load_pred(fname); y = d[target].values.astype(int); ev = d.event_id.values
    sc = {c: d[c].values.astype(float) for c in MODELS}
    uniq = np.unique(ev); idx = {e: np.where(ev == e)[0] for e in uniq}
    rng = np.random.default_rng(SEED)
    cap = {c: [] for c in MODELS}
    for _ in range(B):
        ii = np.concatenate([idx[e] for e in rng.choice(uniq, size=len(uniq), replace=True)])
        for c in MODELS:
            cap[c].append(capture(y[ii], sc[c][ii], b))
    cap = {c: np.array(v) for c, v in cap.items()}
    out = {}
    for c in MODELS:
        out[c] = (np.percentile(cap[c], [2.5, 97.5]), np.percentile(cap[c] - cap["1 단일 지표"], [2.5, 97.5]))
    return out


# ── 부분식별 계산 ─────────────────────────────────────────────────────────────
def maj_poly(k):
    from math import comb
    from numpy.polynomial import polynomial as Pn
    need = k // 2 + 1; c = np.zeros(k + 1)
    for j in range(need, k + 1):
        t = Pn.polymul(np.array([float(comb(k, j))]), Pn.polypow([0, 1], j)); t = Pn.polymul(t, Pn.polypow([1, -1], k - j))
        c = Pn.polyadd(c, t)
    return c


def M3(p, rho):
    """한 패널의 다수결이 A 일 확률. ρ = 패널 안 두 심판 표의 상관(공통 충격), 0 이면 조건부 독립."""
    c = maj_poly(3); p = np.asarray(p, float)
    if rho == 0:
        from numpy.polynomial import polynomial as Pn
        return Pn.polyval(p, c)
    nu = (1 - rho) / rho; mom = np.ones_like(p); out = np.full_like(p, c[0])
    for j in range(1, len(c)):
        mom = mom * (p * nu + (j - 1)) / (nu + (j - 1)); out = out + c[j] * mom
    return out


@st.cache_data
def r3_bounds(S: float, rho: float):
    grid = np.linspace(0, 1, 201)
    m = M3(grid, rho); f = 2 * m * (1 - m); g = (1 - rho) * 3 * grid * (1 - grid)
    res = []
    for sense in (1, -1):
        r = optimize.linprog(sense * f, A_eq=np.vstack([g, np.ones_like(g)]), b_eq=[S, 1.0], bounds=[(0, None)] * len(grid), method="highs")
        res.append(sense * r.fun if r.success else np.nan)
    return res[0], res[1]


def beta_r3(S: float, rho: float):
    """G = 대칭 Beta(α, α) 를 더 가정한 값. α 하나를 S 에 맞춘다."""
    S_eff = S / (1 - rho)
    if S_eff >= 0.75:
        return np.nan, np.nan
    al = 2 * S_eff / (3 - 4 * S_eff)
    from scipy import special
    x, w = special.roots_jacobi(40, al - 1, al - 1); p = (x + 1) / 2
    m = M3(p, rho)
    return al, float(np.sum(w * 2 * m * (1 - m)) / np.sum(w))


# ── 화면 ─────────────────────────────────────────────────────────────────────
st.title("MMA 심판 판정의 불일치 — 진단과 설명")
st.caption("인하대 산업공학 종합설계 2026-2 · 김영휘 · UFC 판정 경기 2014-01~2026-09 · 공개 가공 자료(라운드 ID·라벨·예측값)만 사용")

tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs(["요약", "위험점수 상위 포착", "주 모형의 계수", "패널을 바꾸면", "동기 사례", "자료와 한계"])

with tab0:
    lab = load_labels()
    ho = load_pred(SETS["시기 분리 평가 (2024-01~2026-09)"]); cv = load_pred(SETS["교차검증 (2014~2023)"])
    c1, c2, c3, c4 = st.columns(4)
    if lab is not None:
        c1.metric("라운드 갈림 비율", f"{100*lab.y_split.mean():.1f}%", help=f"3인 완비 {len(lab):,}라운드 중 세 심판의 승자 판단이 2-1 로 갈린 라운드")
    yh = ho.y_split.values.astype(int)
    c2.metric("시기 분리 평가 라운드", f"{len(ho):,}", help="2014~2023 으로 학습한 모형을 2024-01~2026-09 에 한 번 적용")
    cl = capture(yh, ho["2 로지스틱"].values, 0.2); cb = capture(yh, ho["3 부스팅"].values, 0.2); cs = capture(yh, ho["1 단일 지표"].values, 0.2)
    c3.metric("상위 20% 포착률 · 로지스틱 (주)", f"{100*cl:.1f}%", f"{100*(cl-cs):+.1f}%p vs 단일 지표")
    c4.metric("상위 20% 포착률 · 부스팅 (비교)", f"{100*cb:.1f}%", f"{100*(cb-cs):+.1f}%p vs 단일 지표")
    st.markdown(
        "- **진단**: 같은 라운드를 본 세 심판이 서로 다른 쪽을 고르는 일(갈림)은 참값 없이 관측된다. 갈림은 접전·조용한 라운드에 몰린다.\n"
        "- **설명**: 경기 기록으로 만든 위험점수의 상위 20%에 갈린 라운드가 무작위보다 많이 몰린다. 주 모형(로지스틱)의 단일 지표 대비 추가 이득은 "
        "시기 분리 평가에서 통계적으로 확정하지 못했고, 비교 모형(부스팅)에서는 관측됐다 — 구간은 '위험점수 상위 포착' 탭.\n"
        "- **부분식별**: 패널을 바꾸면 승자가 달라질 확률은 가정 아래 범위로만 말할 수 있다 — '패널을 바꾸면' 탭.\n"
        "- 위험점수 상위 포착률은 불일치가 점수 상위에 몰리는 정도이며, 인과적 설명력이나 실제 재검토 효과를 뜻하지 않는다.")

with tab1:
    a, b, c = st.columns([2, 2, 3])
    set_name = a.radio("평가 자료", list(SETS), index=0)
    target = b.radio("세로축", ["y_split", "y_decisive"], format_func=lambda t: {"y_split": "갈린 라운드 전부", "y_decisive": "결정적 갈림 (소수 심판 카드 승자가 바뀌는)"}[t])
    top = c.slider("위험점수 상위 비율", 1, 50, 20, format="%d%%") / 100
    fname = SETS[set_name]; d = load_pred(fname); y = d[target].values.astype(int); n, npos = len(y), int(y.sum()); k = k_of(n, top)
    cu = curve(fname, target)
    line = alt.Chart(cu).mark_line().encode(
        x=alt.X("상위 비율:Q", axis=alt.Axis(format="%"), title="위험점수 상위 비율"),
        y=alt.Y("포착률:Q", axis=alt.Axis(format="%"), title="갈린 라운드 포착률"),
        color=alt.Color("모형:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values()))),
        strokeDash=alt.condition(alt.datum.모형 == "무작위", alt.value([4, 4]), alt.value([0])))
    rule = alt.Chart(pd.DataFrame({"x": [top]})).mark_rule(color="#d93025").encode(x="x:Q")
    st.altair_chart((line + rule).properties(height=360), use_container_width=True)
    show_ci = st.checkbox("95% 구간 계산 (이벤트 재표집 200회, 수 초 걸림)", value=False)
    ci = boot_ci(fname, target, top) if show_ci else None
    rows = [{"모형": "무작위", "포착률": f"{100*top:.1f}%", "무작위 대비": "1.00배", "단일 지표 대비 %p": "—",
             "선정 100라운드당 발견": f"{100*npos*top/k:.2f}", "전체 100라운드당 발견": f"{100*npos/n*top:.2f}"}]
    base = capture(y, d["1 단일 지표"].values, top)
    for col, nm in MODELS.items():
        cpt = capture(y, d[col].values.astype(float), top)
        r = {"모형": nm, "포착률": f"{100*cpt:.1f}%", "무작위 대비": f"{cpt/top:.2f}배",
             "단일 지표 대비 %p": "—" if col == "1 단일 지표" else f"{100*(cpt-base):+.1f}",
             "선정 100라운드당 발견": f"{cpt*npos/k*100:.2f}", "전체 100라운드당 발견": f"{cpt*npos/n*100:.2f}"}
        if ci:
            (l1, h1), (l2, h2) = ci[col]
            r["포착률"] += f" ({100*l1:.1f}~{100*h1:.1f})"
            if col != "1 단일 지표":
                r["단일 지표 대비 %p"] += f" ({100*l2:+.1f}~{100*h2:+.1f})"
        rows.append(r)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f"평가 라운드 n = {n:,}, 양성 {npos:,} ({100*npos/n:.1f}%), 상위 k = {k:,}. 추가 발견 수 = 포착률 × 양성 수 ÷ 분모 × 100 — 분모가 k 면 '선정 100라운드당', n 이면 '전체 100라운드당'. "
               "평가 자료의 예측을 모두 합쳐 한 번 계산한다. 95% 구간이 0 을 포함하면 '통계적으로 확정하지 못함'이며, 두 방법이 같다는 뜻이 아니다. "
               "보고서의 공식 수치는 사전에 고정한 상위 20% 와 B = 500 재표집으로 낸 `최종평가.md` 를 따른다.")

with tab2:
    p = OUT / "logit_coef.csv"
    if not p.exists():
        st.info("`30_분석/출력/logit_coef.csv` 가 아직 없다 (`최종평가.py --data … --panel …` 실행 시 생긴다).")
    else:
        cf = pd.read_csv(p, encoding="utf-8-sig")
        name = {"sig_close": "유효타 격차 비율 (클수록 일방적)", "sig_tot": "활동량 (유효타 합)", "ctrl_absd": "컨트롤 시간 격차", "round_no": "라운드 번호", "kd_any": "넉다운 발생"}
        cf["변수명"] = cf["변수"].map(name).fillna(cf["변수"])
        pts = alt.Chart(cf).mark_point(filled=True, size=80, color="#257de0").encode(x=alt.X("계수:Q", title="표준화 계수 (로짓, 1 SD 당)"), y=alt.Y("변수명:N", sort=None, title=None))
        bars = alt.Chart(cf).mark_rule(color="#257de0").encode(x="하한:Q", x2="상한:Q", y=alt.Y("변수명:N", sort=None))
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4], color="#9aa0a6").encode(x="x:Q")
        st.altair_chart((bars + pts + zero).properties(height=260), use_container_width=True)
        show = cf[["변수명", "계수", "하한", "상한", "p", "1SD"]].copy(); show["승산비"] = np.exp(show["계수"])
        show = show.round(3); show["p"] = cf["p"].map(lambda v: "< 0.001" if v < 0.001 else f"{v:.3f}")
        st.dataframe(show, hide_index=True, use_container_width=True)
        st.caption("2014~2023 학습 구간, 변수 표준화, 95% 구간은 이벤트 군집 강건 표준오차. 계수는 조건부 연관이며 심판이 실제로 부여하는 채점 가중치나 인과 효과가 아니다. 음수 = 그 값이 클수록 갈림이 덜 일어남.")

with tab3:
    lab = load_labels()
    S0 = float(lab.y_split.mean()) if lab is not None else 0.2215
    st.markdown("**목표량 R₃** = 같은 라운드를 서로 독립인 두 3인 패널이 보았을 때 두 패널의 다수결 승자가 다를 확률. 관측되는 것은 갈림 비율 S 하나뿐이라 R₃ 는 한 값으로 정해지지 않는다.")
    a, b = st.columns(2)
    S = a.slider("갈림 비율 S", 0.05, 0.40, round(S0, 5), 0.00001, format="%.5f", help=f"관측값 {S0:.5f} (반올림 전 값을 그대로 쓴다)")
    rho = b.slider("패널 안 두 심판 표의 상관 ρ (공통 충격)", 0.0, 0.30, 0.0, 0.01, help="0 = 패널 내 조건부 독립(A3)")
    lo, hi = r3_bounds(S, rho); al, rb = beta_r3(S, rho)
    m1, m2, m3 = st.columns(3)
    m1.metric("식별 범위 하한", f"{100*lo:.2f}%"); m2.metric("식별 범위 상한", f"{100*hi:.2f}%")
    m3.metric("대칭 베타 가정 값", "—" if np.isnan(rb) else f"{100*rb:.2f}%", help=None if np.isnan(al) else f"α = {al:.3f}")
    rows = []
    for r_ in np.round(np.arange(0, 0.301, 0.02), 2):
        l_, h_ = r3_bounds(S, float(r_)); rows += [{"ρ": r_, "끝": "하한", "R₃": l_}, {"ρ": r_, "끝": "상한", "R₃": h_}]
    band = pd.DataFrame(rows).pivot(index="ρ", columns="끝", values="R₃").reset_index()
    area = alt.Chart(band).mark_area(opacity=0.25, color="#257de0").encode(x=alt.X("ρ:Q"), y=alt.Y("하한:Q", axis=alt.Axis(format="%"), title="R₃ 식별 범위"), y2="상한:Q")
    st.altair_chart(area.properties(height=260), use_container_width=True)
    st.markdown(
        "**가정.** A1 각 심판의 라운드 판정은 이진. A2 라운드마다 모든 심판에게 같은 판정확률 p(라운드의 모호함). "
        "A3 p 가 주어지면 패널 안 세 심판은 독립(ρ = 0). A4 새 패널은 같은 모집단에서, p 가 주어지면 기존 패널과 독립.\n\n"
        "**세 종류의 숫자를 구분한다.** 식별 범위는 가정과 S 가 허용하는 전 범위이고 신뢰구간이 아니다. 베타 값은 그 안에서 분포를 하나 더 가정한 점이다. "
        "S 를 표본에서 추정해 생기는 흔들림은 별개다.\n\n"
        "**A3 를 자유롭게 풀면** 같은 S 로 R₃ 가 0% (다수 쪽은 늘 같고 소수 의견만 나옴) 에서 50% (다수 쪽이 패널마다 반반) 까지 모두 가능하다. "
        "위 그림의 공통 충격 모형은 그중 한 가지 모양이고, 이 모양에서는 ρ 가 클수록 범위가 올라간다.")

with tab4:
    p = sorted(OUT.glob("동기사례_*.csv"))
    if not p:
        st.info("`30_분석/출력/동기사례_6740.csv` 가 아직 없다.")
    else:
        e = pd.read_csv(p[0], encoding="utf-8-sig")
        A_, B_ = e.fighter_a.iloc[0], e.fighter_b.iloc[0]
        st.subheader(f"{e.event.iloc[0]} ({e.date.iloc[0]}) — {A_} 대 {B_}")
        jud = [c for c in e.columns if c.startswith("judge_")]
        tbl = pd.DataFrame({"라운드": e["round"].astype(str) + "R"})
        for c in jud:
            tbl[f"심판 {c[-1]}"] = e[c]
        tbl["유효타"] = e.sig_a.astype(str) + "-" + e.sig_b.astype(str)
        tbl["컨트롤(초)"] = e.ctrl_a.astype(str) + "-" + e.ctrl_b.astype(str)
        tbl["갈림"] = np.where(e.split == 1, "○", "")
        tbl["로지스틱 위험 순위 (상위 %)"] = e.logit_top_pct
        st.dataframe(tbl, hide_index=True, use_container_width=True)
        cards = {c[-1]: int(e[c].iloc[0]) for c in e.columns if c.startswith("card_")}
        st.markdown(" · ".join(f"심판 {j} 카드: {A_ if v > 0 else B_ if v < 0 else '무승부'} ({v:+d})" for j, v in cards.items()))
        st.caption("유효타·컨트롤은 앞이 " + A_ + ". 위험 순위는 이 경기를 학습에 넣지 않은 교차검증 예측. 심판은 A/B/C 로 가렸다.")

with tab5:
    st.markdown(
        "- **원자료는 없다.** 심판 점수는 mmadecisions.com 에서 2026-09 에 수집했고 재배포 조건을 확인하지 못해 공개하지 않는다. 이 대시보드는 라운드 ID·갈림 라벨·모형 예측값만 쓴다.\n"
        "- **시기 분리 평가 자료의 노출 이력.** 2024년 이후 자료는 전 기간 진단 분석과 9/29·10/02 예비 평가 2회에 쓰였다. 2026-11-29 사전 명세에 따라 한 번 평가했다.\n"
        "- **주 모형은 로지스틱**(사전 지정), 부스팅은 비교 모형이다. 평가 결과를 본 뒤 최종 모형을 바꾸지 않았다.\n"
        "- **개인 심판은 지목하지 않는다.**\n"
        "- 예측은 경기가 끝난 뒤의 기록을 쓰므로 운영 도구가 아니라 설명 모형이다.\n"
        "- 코드·문서: 저장소 README, 최종보고서(`40_산출물/최종/최종보고서.md`), 의사결정 기록(`00_기획/의사결정_기록.md`).")
