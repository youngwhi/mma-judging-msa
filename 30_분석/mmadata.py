#!/usr/bin/env python3
"""mmadecisions 심판 점수 — 공통 로더. 표본 사다리와 a/b 라벨 규약을 한 곳에 모은다.

왜 만들었나 (2026-09-10)
    2026-09-09까지 Phase 2 스크립트 5개가 각자 데이터를 읽고 각자 필터링했다.
    그 결과 문서마다 표본이 달랐는데(27,351 / 27,143 / 8,972 / 26,031)
    **어느 문서에도 서로의 관계가 적혀 있지 않았다.** 값은 전부 재현됐으므로
    계산이 틀린 게 아니라 정의가 흩어져 있던 것이다.

    더 큰 문제도 여기서 나왔다. `fighter_a`가 페이지 표시 순서라고 가정하고
    분석을 쌓았는데, 실제로는 **100% 승자**였다. 승자는 심판 점수의 합으로
    정해지므로, 그걸로 부품(라운드)에 라벨을 붙이면 라운드 간 변동이 인위적으로
    줄고 %GRR이 부풀려진다. 실측 64.5% vs 52.9%.

    두 사고 모두 "각 스크립트가 알아서 읽는" 구조가 원인이다. 그래서 읽기와
    라벨 붙이기를 여기로 모은다.

설계 원칙
    1. 필터는 지우지 않고 **플래그로 표시한다.** 각 스크립트가 필요한 것만 고른다.
    2. a/b 라벨 규약은 **인자를 안 주면 예외를 낸다.** 기본값을 두면 또 조용히 물려받는다.
    3. 표본 사다리 표를 코드가 생성한다. 사람이 문서에 옮겨 적지 않는다.

표본 사다리
    L0 전체        scores_long 중복 제거
    L1 날짜있음    이벤트 날짜 파싱 성공        (시계열·체제 분할에 필요)
    L2 유효점수    무승부 점수(10-10) 제외      (이항 반응변수 모형에 필요)
    L3 3인완비     L2 통과 심판이 3명인 라운드   (라운드 내 비교에 필요)

    사다리는 **누적이며 순서가 있다.** L3를 원본 기준으로 세면 8,994라운드,
    L2를 먼저 적용하고 세면 8,972라운드다. 22라운드 차이가 생긴다.
    라운드 안에서 심판끼리 비교하는 분석(순열검정 등)은 후자가 맞다.

a/b 라벨 규약
    "as_is"   원본 그대로 — fighter_a = 승자. **분산분해에 쓰면 안 된다.**
              기술통계·품질점검처럼 방향이 무관한 용도로만.
    "random"  경기별로 부호를 무작위 반전(시드 고정). MSA의 '부품 라벨은 임의'
              원칙에 가장 충실하다. 분산분해 주 규약 후보.
    "metric"  객관 지표(유효타 등) 우세 쪽을 a로. 심판과 독립이라 순환은 없지만
              지표가 승패와 상관되므로 분모를 다소 깎는다. 민감도용.
    "abs"     |점수차|. 방향 개념 자체를 버린다.

사용법
    import mmadata as md
    df = md.load(["...2014-2024", "...2025-2026"])
    print(md.ladder_md(df))
    df = md.orient(df, how="random", seed=20260910)   # 'd' 컬럼이 생긴다
    ana = md.subset(df, "L2", "L3")
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["load", "ladder", "ladder_md", "orient", "subset",
           "attach_fan", "assert_fighter_a_is_winner"]

ORIENTATIONS = ("as_is", "random", "metric", "abs")
DEFAULT_SEED = 20260910


# ── 로드 ────────────────────────────────────────────────────────────────────

def load(dirs) -> pd.DataFrame:
    """심판×라운드 표를 만든다. 행은 지우지 않고 플래그만 붙인다.

    반환 컬럼 (원본 외)
        date            이벤트 날짜 (NaT 가능)
        round_key       경기_R라운드
        fight_id        = decision_id (문자열)
        diff_raw        score_a - score_b, **원본 방향(= 승자 기준)**
        n_judges_round  그 라운드에 기록된 심판 수 (원본 기준)
        n_judges_valid  무승부 점수를 뺀 뒤의 심판 수 (라운드 내 비교 기준)
        L1_날짜있음 / L2_유효점수 / L3_3인완비   bool 플래그
    """
    dirs = [Path(d) for d in dirs]
    s = pd.concat([pd.read_csv(d / "scores_long.csv") for d in dirs],
                  ignore_index=True).drop_duplicates(["decision_id", "judge_id", "round"])
    m = pd.concat([pd.read_csv(d / "decisions.csv") for d in dirs],
                  ignore_index=True).drop_duplicates("decision_id")
    m["date"] = pd.to_datetime(m["event_date"], format="%B %d, %Y", errors="coerce")

    keep = ["decision_id", "date", "event_name", "winner", "loser", "referee"]
    df = s.merge(m[[c for c in keep if c in m.columns]], on="decision_id", how="left")

    df["fight_id"] = df["decision_id"].astype(str)
    df["round_key"] = df["fight_id"] + "_R" + df["round"].astype(str)
    df["diff_raw"] = df["score_a"] - df["score_b"]
    df["n_judges_round"] = df.groupby("round_key")["judge_id"].transform("size")
    # 무승부 점수(10-10)를 뺀 뒤의 심판 수. 라운드 내 비교는 이쪽이 기준이다.
    # 순서가 중요하다 — 원본 기준으로 세면 3인 완비 라운드가 8,994,
    # 무승부 점수를 먼저 빼고 세면 8,972다. 22라운드가 갈린다.
    df["n_judges_valid"] = (df["diff_raw"] != 0).groupby(df["round_key"]).transform("sum")

    df["L1_날짜있음"] = df["date"].notna()
    df["L2_유효점수"] = df["diff_raw"] != 0
    df["L3_3인완비"] = df["n_judges_valid"] == 3

    df.attrs["소스"] = [str(d) for d in dirs]
    df.attrs["메타판정수"] = int(m["decision_id"].nunique())
    return df


def load_fan(dirs) -> pd.DataFrame:
    dirs = [Path(d) for d in dirs]
    return pd.concat([pd.read_csv(d / "fan_rounds.csv") for d in dirs],
                     ignore_index=True).drop_duplicates()


# ── 표본 사다리 ─────────────────────────────────────────────────────────────

FLAGS = ["L1_날짜있음", "L2_유효점수", "L3_3인완비"]


def subset(df: pd.DataFrame, *levels: str) -> pd.DataFrame:
    """플래그 이름(또는 'L1'/'L2'/'L3')으로 부분표본을 고른다."""
    mask = pd.Series(True, index=df.index)
    for lv in levels:
        col = next((f for f in FLAGS if f == lv or f.startswith(lv + "_")), None)
        if col is None:
            raise KeyError(f"알 수 없는 수준: {lv} (가능: {FLAGS})")
        mask &= df[col]
    return df[mask].copy()


def ladder(df: pd.DataFrame) -> pd.DataFrame:
    """누적 사다리 — 각 단계에서 남는 표본 크기."""
    rows, mask = [], pd.Series(True, index=df.index)
    steps = [("L0 전체", None)] + [(f, f) for f in FLAGS]
    for label, col in steps:
        if col:
            mask = mask & df[col]
        d = df[mask]
        rows.append({
            "수준": label,
            "심판×라운드": len(d),
            "라운드": d.round_key.nunique(),
            "경기": d.fight_id.nunique(),
            "심판": d.judge_id.nunique(),
        })
    out = pd.DataFrame(rows)
    out["직전 대비"] = -out["심판×라운드"].diff().fillna(0).astype(int)
    return out


def ladder_md(df: pd.DataFrame) -> str:
    t = ladder(df)
    meta = df.attrs.get("메타판정수")
    L = ["| 수준 | 심판×라운드 | 라운드 | 경기 | 심판 | 직전 대비 |",
         "|---|---:|---:|---:|---:|---:|"]
    for _, r in t.iterrows():
        drop = "" if r["직전 대비"] == 0 else f"−{r['직전 대비']:,}"
        L.append(f"| {r['수준']} | {r['심판×라운드']:,} | {r['라운드']:,} | "
                 f"{r['경기']:,} | {r['심판']} | {drop} |")
    note = ""
    if meta:
        gap = meta - int(t.loc[0, "경기"])
        note = (f"\n\n> `decisions.csv`의 판정은 **{meta:,}건**이다. 위 표의 경기 수와 "
                f"{gap}건 차이가 나는 것은 메타는 있으나 라운드별 점수가 없는 판정이 "
                f"{gap}건이기 때문이다(원본 한계). **두 숫자를 섞어 쓰지 말 것.**")
    return "\n".join(L) + note


# ── a/b 라벨 규약 ───────────────────────────────────────────────────────────

def assert_fighter_a_is_winner(df: pd.DataFrame) -> float:
    """fighter_a가 승자인지 실측한다. 2026-09-09 사고의 재발 방지용."""
    def last(x):
        return str(x).strip().lower().split()[-1] if isinstance(x, str) else ""
    d = df.dropna(subset=["winner"]).drop_duplicates("decision_id")
    return float((d.fighter_a.map(last) == d.winner.map(last)).mean())


def orient(df: pd.DataFrame, how: str, *, seed: int = DEFAULT_SEED,
           metric_col: str | None = None) -> pd.DataFrame:
    """분석용 점수차 `d`를 만든다. **how는 필수다** — 기본값을 두지 않는다.

    `fighter_a`는 원본에서 승자이므로(실측 100%), 방향을 그대로 쓰면 부품 라벨이
    측정 결과에 의존하게 된다. 분산분해에서는 반드시 규약을 바꿔야 한다.
    """
    if how not in ORIENTATIONS:
        raise ValueError(f"how는 {ORIENTATIONS} 중 하나여야 한다. 받은 값: {how!r}")
    out = df.copy()

    if how == "as_is":
        out["d"] = out["diff_raw"]
        out["_방향_경고"] = "fighter_a=승자. 분산분해에 쓰지 말 것"
    elif how == "abs":
        out["d"] = out["diff_raw"].abs()
    elif how == "random":
        # 경기 id를 시드와 함께 해싱한다. 표본을 잘라도 같은 경기는 같은 부호를 받는다.
        def sign(fid: str) -> int:
            h = hashlib.blake2b(f"{seed}:{fid}".encode(), digest_size=8).digest()
            return 1 if h[0] % 2 == 0 else -1
        out["_flip"] = out["fight_id"].map(sign)
        out["d"] = out["diff_raw"] * out["_flip"]
    else:  # metric
        if metric_col is None or metric_col not in out.columns:
            raise ValueError("how='metric'에는 metric_col이 필요하다 "
                             "(예: 'sig_diff'). 키매칭 패널을 먼저 붙일 것")
        sgn = np.sign(out[metric_col]).replace(0, 1)
        out["_flip"] = sgn.astype(int)
        out["d"] = out["diff_raw"] * out["_flip"]

    out.attrs = dict(df.attrs)
    out.attrs["라벨규약"] = how
    out.attrs["라벨시드"] = seed if how == "random" else None
    return out


# ── 팬 스코어카드 ───────────────────────────────────────────────────────────

def attach_fan(df: pd.DataFrame, fan: pd.DataFrame, *, clip: float = 0.02,
               draw: str = "exclude") -> tuple[pd.DataFrame, dict]:
    """라운드별 팬 편향을 붙이고, 앵커 품질 지표를 함께 돌려준다.

    fan_rounds 구조
        (decision_id, round, score, fighter, pct) — 라운드당 pct 합이 약 100.
        `fighter`에는 선수명 외에 **"Draw"** 가 들어간다(팬이 무승부로 본 표).
        평균 4.2%, 이게 있는 라운드 3,289개.

    draw 처리
        "exclude"  무승부 표를 분모에서 뺀다 (2026-09-09 라쉬 스크립트와 동일)
        "half"     무승부 표를 양쪽에 절반씩 나눈다

    왜 지표를 함께 돌려주는가
        2026-09-09 라쉬 스크립트는 `fan_logit.notna()`로 거른 **뒤에** 커버리지를
        재서 항상 100%가 나왔다(실제 99.7%). 그리고 팬이 만장일치인 라운드가
        26%인데 전부 clip 상한 같은 값으로 눌린다 — 앵커의 4분의 1이 동일 값이라는
        뜻이라 γ 해석에 영향이 있다. 둘 다 보이게 만든다.
    """
    if draw not in ("exclude", "half"):
        raise ValueError("draw는 'exclude' 또는 'half'")
    fan = fan.drop_duplicates(["decision_id", "round", "score", "fighter"])
    key = df.drop_duplicates("decision_id")[["decision_id", "fighter_a", "fighter_b"]]
    fj = fan.merge(key, on="decision_id", how="inner")
    fj["side"] = np.where(fj.fighter == fj.fighter_a, "a",
                 np.where(fj.fighter == fj.fighter_b, "b",
                 np.where(fj.fighter.astype(str).str.strip().str.lower() == "draw",
                          "draw", "기타")))
    unknown = int((fj.side == "기타").sum())

    g = fj.pivot_table(index=["decision_id", "round"], columns="side",
                       values="pct", aggfunc="sum").reset_index()
    for c in ("a", "b", "draw"):
        if c not in g:
            g[c] = 0.0
    g[["a", "b", "draw"]] = g[["a", "b", "draw"]].fillna(0.0)

    pa, pb = g["a"].copy(), g["b"].copy()
    if draw == "half":
        pa, pb = pa + g["draw"] / 2, pb + g["draw"] / 2
    tot = (pa + pb).replace(0, np.nan)
    g["fan_lean"] = pa / tot
    lean = g["fan_lean"].clip(clip, 1 - clip)
    g["fan_logit"] = np.log(lean / (1 - lean))

    out = df.merge(g[["decision_id", "round", "fan_lean", "fan_logit"]],
                   on=["decision_id", "round"], how="left")

    have = out["fan_logit"].notna()
    at_edge = out.loc[have, "fan_lean"]
    info = {
        "커버리지": float(have.mean()),                     # 거르기 **전** 기준
        "상한포화": float((at_edge >= 1 - clip).mean()),
        "하한포화": float((at_edge <= clip).mean()),
        "무승부표_평균비중": float(g.loc[g.draw > 0, "draw"].mean()) if (g.draw > 0).any() else 0.0,
        "미분류_팬행": unknown,
        "draw처리": draw,
    }
    out.attrs = dict(df.attrs)
    out.attrs["팬앵커"] = info
    return out, info


# ── 자기점검 ────────────────────────────────────────────────────────────────

def selfcheck(dirs) -> None:
    """인수 테스트 — 2026-09-09 이전 문서들의 표본을 재현하는지 확인한다.

    데이터가 갱신되면 이걸 먼저 돌린다. 숫자가 달라지면 그 자체가 신호다.
    """
    df = load(dirs)
    fan = load_fan(dirs)

    print("## 표본 사다리\n")
    print(ladder_md(df))

    print("\n\n## 문서 재현 점검\n")
    print("| 문서 | 정의 | 행 | 라운드 | 경기 | 심판 | 기대값 | |")
    print("|---|---|---:|---:|---:|---:|---|---|")
    withfan, info = attach_fan(df, fan)
    rasch = subset(withfan, "L1", "L2")
    rasch = rasch[rasch.fan_logit.notna()]
    cases = [
        ("데이터품질점검", "L0", df, (27351, 9208, 2910, 357)),
        ("혼합모형",       "L1", subset(df, "L1"), (27351, 9208, 2910, 357)),
        ("라쉬",           "L1+L2+팬", rasch, (27143, 9149, 2902, 357)),
        ("경기내재현성",   "L1+L2+L3", subset(df, "L1", "L2", "L3"), (26916, 8972, 2851, 353)),
    ]
    for name, defn, d, exp in cases:
        got = (len(d), d.round_key.nunique(), d.fight_id.nunique(), d.judge_id.nunique())
        mark = "○" if got == exp else "✗"
        print(f"| {name} | `{defn}` | {got[0]:,} | {got[1]:,} | {got[2]:,} | {got[3]} | "
              f"{exp[0]:,} / {exp[1]:,} / {exp[2]:,} / {exp[3]} | {mark} |")

    print("\n\n## a/b 라벨 규약\n")
    r = assert_fighter_a_is_winner(df)
    print(f"- `fighter_a == winner` 실측: **{100 * r:.1f}%** "
          + ("→ 방향은 승자 기준이다. 분산분해에서 `as_is`를 쓰면 안 된다."
             if r > 0.95 else "→ 가정 재확인 필요"))
    print()
    print("| 규약 | 점수차 평균 | 점수차 분산 |")
    print("|---|---:|---:|")
    for how in ("as_is", "random", "abs"):
        d = orient(df, how=how)["d"]
        print(f"| `{how}` | {d.mean():+.4f} | {d.var():.4f} |")

    print("\n\n## 팬 앵커 품질\n")
    print(f"- 커버리지 **{100 * info['커버리지']:.1f}%** (거르기 전 기준)")
    print(f"- 로짓 상한 포화 **{100 * info['상한포화']:.1f}%** / 하한 포화 "
          f"{100 * info['하한포화']:.1f}%")
    print(f"- 팬 무승부 표 평균 비중 {info['무승부표_평균비중']:.1f}% "
          f"(처리: `{info['draw처리']}`) / 미분류 행 {info['미분류_팬행']}")
    print("\n> 앵커의 4분의 1이 상한에 눌려 같은 값이다. 라쉬 γ를 해석할 때 "
          "이 포화를 감안해야 한다.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        sys.exit("사용법: python mmadata.py <데이터폴더> [<데이터폴더> ...]")
    selfcheck(sys.argv[1:])
