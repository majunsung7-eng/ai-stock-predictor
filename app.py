"""
AI 주가 예측 — 웹 앱 (Streamlit)

실행:   streamlit run app.py
        → 브라우저에서 http://localhost:8501 이 열립니다.
필요:   stock_predictor.py, stock_forecaster.py 가 같은 폴더에 있어야 합니다.
"""
import contextlib
import io
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import stock_forecaster as sf
import stock_predictor as sp
import trade_tools as tt
from dt_page import page_daytrade
from toss_client import TossError, TossReadOnly, num, to_yahoo

st.set_page_config(page_title="AI 주가 예측", page_icon="📈", layout="wide")

DISCLAIMER = ("교육·연구용 도구입니다. 투자 조언이 아니며, 주가는 누구도 정확히 예측할 수 "
              "없습니다. 이 결과만 보고 매매하지 마세요.")
EXAMPLES = {"애플 (AAPL)": "AAPL", "엔비디아 (NVDA)": "NVDA", "마이크로소프트 (MSFT)": "MSFT",
            "테슬라 (TSLA)": "TSLA", "SpaceX (SPCX)": "SPCX", "나스닥100 ETF (QQQ)": "QQQ",
            "삼성전자 (005930.KS)": "005930.KS", "SK하이닉스 (000660.KS)": "000660.KS",
            "한국항공우주 (047810.KS)": "047810.KS", "현대로템 (064350.KS)": "064350.KS",
            "직접 입력": ""}


def secret_key():
    try:
        return st.secrets.get("ALPHAVANTAGE_API_KEY", "")
    except Exception:
        return os.environ.get("ALPHAVANTAGE_API_KEY", "")


class RunError(Exception):
    pass


@contextlib.contextmanager
def captured():
    """콘솔 출력(데이터 로딩 기록)을 모아서 화면에 보여주기 위해 가로챔."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            yield buf
    except SystemExit as e:                       # 원본 코드의 sys.exit(메시지)
        raise RunError(str(e.code) if e.code else buf.getvalue()[-300:])


def load_prices(ticker, years, demo):
    if demo:
        return sp.make_demo_data(n_days=years * 252), sp.exchange_for("")
    ex = sp.exchange_for(ticker)
    return sp.load_yahoo(ticker, years, ex), ex


# --------------------------------------------------------------------------
# 계산 (결과는 1시간 동안 캐시 → 같은 조건으로 다시 누르면 바로 나옴)
# --------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def run_daily(ticker, years, model, news_key, compare, demo, fast=False):
    with captured() as log:
        df, ex = load_prices(ticker, years, demo)
        if len(df) < sp.TRADING_DAYS * 4:
            raise RunError(f"거래 기록이 {len(df)}일뿐이라 내일 예측 모델을 학습·검증할 수 없어요(최소 약 4년). "
                           "신규 상장 종목은 '몇 달 뒤 가격' 메뉴에서 움직일 수 있는 범위를 볼 수 있어요.")
        extras, ctx = (None, {}) if demo else sp.build_event_features(
            ticker, df, ex, years, news_key or None, 24)
        X, y, next_ret, latest = sp.build_dataset(df, extras)
        if len(X) < sp.TRADING_DAYS * 3:
            raise RunError(f"거래 기록이 {len(df)}일뿐이라 내일 예측 모델을 검증할 수 없어요(최소 약 3년). "
                           "신규 상장 종목은 '몇 달 뒤 가격' 메뉴에서 움직일 수 있는 범위를 볼 수 있어요.")
        probs = sp.walk_forward(X, y, model, step=63 if fast else 21)
        res, equity = sp.evaluate(probs, y, next_ret, 0.5, 5)
        base = None
        if compare and extras is not None:
            cols = sp.build_features(df).columns
            base, _ = sp.evaluate(sp.walk_forward(X[cols], y, model), y, next_ret, 0.5, 5)
        m = sp.make_model(model).fit(X, y)
        p_up = float(m.predict_proba(latest)[0, 1])
        imp = sp.feature_importance(m, X, y).head(10)
    flags = {k: bool(latest[k].iloc[0]) for k in ("earn_next_day", "fomc_next_day") if k in latest}
    return {"res": res, "base": base, "equity": equity, "probs": probs, "p_up": p_up,
            "imp": imp, "ctx": ctx, "flags": flags, "n_feat": X.shape[1],
            "last_date": df.index[-1].date(), "last_close": float(df["Close"].iloc[-1])}, log.getvalue()


@st.cache_data(ttl=3600, show_spinner=False)
def run_forecast(ticker, years, horizons, fund_key, demo, fast=False):
    with captured() as log:
        df, ex = load_prices(ticker, years, demo)
        if len(df) < sf.FULL_MIN_DAYS:
            return run_short(ticker, df, list(horizons), demo), log.getvalue()
        X, dfk, ctx = sf.prepare(ticker, df, ex, years, fund_key or None, use_events=not demo)
        results, fc = sf.forecast_all(X, dfk, list(horizons), step=63 if fast else sf.MONTH)
        if not results:
            raise RunError("예측할 수 있는 기간이 없어요. 과거 기간(년)을 늘려 보세요.")
    return {"results": results, "fc": fc, "ctx": ctx, "n_feat": X.shape[1],
            "hist": dfk["Close"].iloc[-sp.TRADING_DAYS * 2:],
            "last_date": dfk.index[-1].date(), "price": float(dfk["Close"].iloc[-1])}, log.getvalue()


def run_short(ticker, df, horizons, demo):
    bench = None
    if not demo:
        suffix = ticker.rsplit(".", 1)[-1].upper() if "." in ticker else ""
        try:
            bench = sf.load_close(sf.BENCHMARK.get(suffix, "^GSPC"), 2)
        except Exception:
            bench = None
    fc, info = sf.short_history_forecast(df, horizons, bench)
    return {"mode": "short", "fc": fc, "info": info, "ctx": {},
            "hist": df["Close"], "last_date": df.index[-1].date(), "price": float(df["Close"].iloc[-1])}


# --------------------------------------------------------------------------
# 화면 구성
# --------------------------------------------------------------------------
def money(x):
    return f"{x:,.0f}" if x >= 1000 else f"{x:,.2f}"


def fan_chart(out):
    hist = out["hist"].rename("price").rename_axis("date").reset_index()
    last = hist["date"].iloc[-1]
    rows = [{"date": last, **{k: out["price"] for k in ("q10", "q25", "q50", "q75", "q90")}}]
    for h, f in out["fc"].values():
        q = out["price"] * np.exp(f["q"])
        rows.append({"date": last + pd.offsets.BDay(h), "q10": q[0], "q25": q[1],
                     "q50": q[2], "q75": q[3], "q90": q[4]})
    band = pd.DataFrame(rows)
    x = alt.X("date:T", title=None)
    y_scale = alt.Scale(zero=False)
    line = alt.Chart(hist).mark_line(color="#374151", strokeWidth=1.4).encode(
        x, alt.Y("price:Q", title="가격", scale=y_scale),
        tooltip=[alt.Tooltip("date:T", title="날짜"), alt.Tooltip("price:Q", title="종가", format=",.2f")])
    b80 = alt.Chart(band).mark_area(color="#93c5fd", opacity=0.45).encode(x, alt.Y("q10:Q", scale=y_scale), y2="q90:Q")
    b50 = alt.Chart(band).mark_area(color="#3b82f6", opacity=0.45).encode(x, alt.Y("q25:Q", scale=y_scale), y2="q75:Q")
    mid = alt.Chart(band).mark_line(color="#1d4ed8", strokeWidth=2.5, point=True).encode(
        x, alt.Y("q50:Q", scale=y_scale),
        tooltip=[alt.Tooltip("date:T", title="목표일"), alt.Tooltip("q50:Q", title="예상가", format=",.2f"),
                 alt.Tooltip("q10:Q", title="80% 하단", format=",.2f"),
                 alt.Tooltip("q90:Q", title="80% 상단", format=",.2f")])
    return (b80 + b50 + line + mid).properties(height=420)


def show_short(out, name):
    info = out["info"]
    st.subheader(f"{name} · 기준일 {out['last_date']} 종가 {money(out['price'])}")
    st.warning(
        f"**신규 상장 종목 모드** — 거래 기록이 {info['days']}일뿐이라 머신러닝 모델을 학습·검증할 수 "
        "없어요(최소 약 4년 필요). 그래서 오를지 내릴지는 예측하지 않고, 최근 변동 폭을 기준으로 "
        "**가격이 움직일 수 있는 범위**만 보여줘요. 이 범위는 과거 검증을 거치지 않았어요.")
    cols = st.columns(len(out["fc"]))
    for col, (label, (h, f)) in zip(cols, out["fc"].items()):
        q = out["price"] * np.exp(f["q"])
        col.metric(f"{label} 뒤 80% 범위", f"{money(q[0])} ~ {money(q[4])}")
        col.caption(f"50% 범위 {money(q[1])} ~ {money(q[3])}  \n방향: 알 수 없음 (50:50으로 가정)")
    st.altair_chart(fan_chart(out), width="stretch")
    st.caption("가운데 선은 '현재 가격 유지'를 기준선으로 그린 것이지 예측이 아니에요. "
               "기간이 길수록, 그리고 데이터가 짧을수록 실제 범위는 더 넓을 수 있어요.")
    st.markdown("#### 상장 이후 움직임")
    rows = [["상장 후 첫 기록", f"{info['first_date']} · {money(info['first_close'])}"],
            ["첫 기록 대비", f"{info['since_start']:+.1%}"],
            ["최근 1개월", f"{info['ret_1m']:+.1%}"],
            ["최고가 / 최저가", f"{money(info['high'])} / {money(info['low'])}"],
            ["연 환산 변동성", f"{info['vol_annual']:.0%}"]]
    if "beta" in info:
        rows.append(["시장 대비 민감도(베타)", f"{info['beta']:.2f} (시장이 1% 움직일 때 평균 {info['beta']:.1f}%)"])
        rows.append(["시장 지수 변동성", f"{info['bench_vol_annual']:.0%}"])
    st.dataframe(pd.DataFrame(rows, columns=["항목", "값"]), hide_index=True, width="stretch")
    st.info("상장 후 1~2년이 지나 데이터가 쌓이면 일반 머신러닝 예측과 과거 검증을 쓸 수 있어요.")


def show_forecast(out, name):
    if out.get("mode") == "short":
        return show_short(out, name)
    st.subheader(f"{name} · 기준일 {out['last_date']} 종가 {money(out['price'])}")
    cols = st.columns(len(out["fc"]))
    for col, (label, (h, f)) in zip(cols, out["fc"].items()):
        q = out["price"] * np.exp(f["q"])
        col.metric(f"{label} 뒤 예상가", money(q[2]), f"{q[2] / out['price'] - 1:+.1%}")
        col.caption(f"80% 범위 {money(q[0])} ~ {money(q[4])}  \n오를 확률 {f['p_up']:.0%}")

    st.altair_chart(fan_chart(out), width="stretch")
    st.caption("진한 파란 띠: 50% 범위 · 연한 띠: 80% 범위 (10번 중 2번은 벗어날 수 있어요)")

    rows = []
    for label, (h, f) in out["fc"].items():
        q = out["price"] * np.exp(f["q"])
        rows.append({"기간": label,
                     "목표일(약)": str((pd.Timestamp(out["last_date"]) + pd.offsets.BDay(h)).date()),
                     "예상가(중앙)": money(q[2]), "50% 범위": f"{money(q[1])} ~ {money(q[3])}",
                     "80% 범위": f"{money(q[0])} ~ {money(q[4])}", "오를 확률": f"{f['p_up']:.0%}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("#### 과거 검증: 이 방법이 실제로 얼마나 맞았나")
    acc = pd.DataFrame([{
        "기간": k, "검증 횟수": r["indep"], "가격 평균오차": f"{r['mape_model']:.1%}",
        "변화없음 오차": f"{r['mape_naive']:.1%}", "과거추세 오차": f"{r['mape_drift']:.1%}",
        "방향 적중": f"{r['dir_model']:.0%}", "항상상승 적중": f"{r['always_up']:.0%}",
        "80% 범위 적중": f"{r['coverage80']:.0%}", "ML 비중": f"{r['w']:.0%}"}
        for k, r in out["results"].items()])
    st.dataframe(acc, hide_index=True, width="stretch")
    for k, r in out["results"].items():
        st.markdown(f"- **{k}**: {sf.verdict(r)}")
    with st.expander("표 읽는 법"):
        st.markdown(
            "- **가격 평균오차**: 예측 가격이 실제와 평균 몇 % 차이 났는지 (작을수록 좋음)\n"
            "- **변화없음 / 과거추세 오차**: '지금 가격 그대로' 또는 '과거 중간 상승률'로 찍었을 때의 오차\n"
            "- **80% 범위 적중**: 실제 가격이 80% 범위 안에 들어간 비율. 80% 근처면 범위를 믿을 만해요.\n"
            "- **ML 비중**: 과거 성적을 보고 정한 머신러닝 반영 비율. 0%면 ML이 도움이 안 돼서 단순 예측만 쓴다는 뜻이에요.\n"
            "- **검증 횟수**: 겹치지 않는 기간 수. 적을수록 결과가 우연일 수 있어요.")
    ctx = out["ctx"]
    info = []
    if ctx.get("pe") is not None and np.isfinite(ctx["pe"]):
        info.append(f"현재 PER **{ctx['pe']:.1f}배** (최근 4분기 EPS, 최근 발표 {ctx['last_report']:%Y-%m-%d})")
    if ctx.get("fed_rate") is not None:
        info.append(f"연준 기준금리 상단 **{ctx['fed_rate']:.2f}%**")
    if info:
        st.markdown(" · ".join(info))


def show_daily(out, name):
    st.subheader(f"{name} · {out['last_date']} 종가 {money(out['last_close'])} 다음 거래일")
    p, res = out["p_up"], out["res"]
    conf = abs(p - 0.5) * 2
    c1, c2, c3 = st.columns(3)
    c1.metric("오를 확률", f"{p:.1%}")
    c2.metric("예측 방향", "상승 ▲" if p > 0.5 else "하락 ▼")
    c3.metric("확신도", f"{conf:.0%}", "약함" if conf < 0.1 else "보통" if conf < 0.25 else "강함",
              delta_color="off")
    if out["flags"].get("earn_next_day"):
        st.warning("다음 거래일에 실적 발표 반응이 있어요. 평소보다 크게, 예측하기 어렵게 움직일 수 있어요.")
    if out["flags"].get("fomc_next_day"):
        st.warning("다음 거래일에 연준 금리 결정이 있어요. 변동성이 커질 수 있어요.")
    if res["auc"] < 0.53:
        st.error("과거 검증에서 이 종목은 예측력이 거의 없었어요(AUC 0.53 미만). 이 신호는 참고하지 마세요.")

    st.markdown("#### 과거 검증 (학습에 안 쓴 기간)")
    t = pd.DataFrame([
        ["모델 정확도", f"{res['accuracy']:.1%}"],
        ["'항상 상승'으로 찍었을 때", f"{res['baseline_always_up']:.1%}"],
        ["'오늘과 같은 방향'으로 찍었을 때", f"{res['baseline_yesterday']:.1%}"],
        ["AUC (0.50 = 동전 던지기)", f"{res['auc']:.3f}"],
        ["검증한 거래일 수", f"{res['n_days']:,}"]], columns=["항목", "값"])
    a, b = st.columns([1, 2])
    a.dataframe(t, hide_index=True, width="stretch")
    s, bh = res["strategy"], res["buy_hold"]
    b.dataframe(pd.DataFrame({
        "": ["모델 따라 매매", "사서 계속 보유"],
        "총수익": [f"{s[0]:.1%}", f"{bh[0]:.1%}"], "연수익": [f"{s[1]:.1%}", f"{bh[1]:.1%}"],
        "샤프지수": [f"{s[2]:.2f}", f"{bh[2]:.2f}"], "최대 낙폭": [f"{s[3]:.1%}", f"{bh[3]:.1%}"]}),
        hide_index=True, width="stretch")
    b.caption("모델 따라 매매: 오를 확률 50% 초과일 때만 보유, 거래 비용 0.05% 반영")
    st.line_chart(out["equity"].rename(columns={"Model strategy": "모델 따라 매매",
                                               "Buy & hold": "사서 계속 보유"}), height=300)

    if out["base"] is not None:
        st.markdown("#### 이벤트 정보(실적·연준·뉴스)를 넣으면 나아지나?")
        bs = out["base"]
        st.dataframe(pd.DataFrame({
            "": ["가격 정보만", "가격 + 이벤트"],
            "정확도": [f"{bs['accuracy']:.1%}", f"{res['accuracy']:.1%}"],
            "AUC": [f"{bs['auc']:.3f}", f"{res['auc']:.3f}"],
            "샤프지수": [f"{bs['strategy'][2]:.2f}", f"{res['strategy'][2]:.2f}"]}),
            hide_index=True, width="stretch")

    st.markdown("#### 모델이 많이 참고한 정보 (최근 1년)")
    st.bar_chart(out["imp"].rename("중요도"), horizontal=True, height=320)

    ctx = out["ctx"]
    lines = []
    if ctx.get("next_earnings") is not None:
        lines.append(f"다음 실적 발표: **{ctx['next_earnings']:%Y-%m-%d %H:%M} (미국 동부)**")
    if ctx.get("last_surprise"):
        d, v = ctx["last_surprise"]
        lines.append(f"최근 어닝 서프라이즈: **{v:+.1f}%** ({d:%Y-%m-%d})")
    if ctx.get("next_fomc") is not None:
        lines.append(f"다음 연준 금리 결정: **{ctx['next_fomc']:%Y-%m-%d}**")
    if ctx.get("fed_rate"):
        d, r = ctx["fed_rate"]
        lines.append(f"연준 기준금리: **{r - 0.25:.2f}~{r:.2f}%**")
    if lines:
        st.markdown("#### 이벤트 정보")
        st.markdown("\n".join(f"- {x}" for x in lines))
    if ctx.get("headlines") is not None:
        h = ctx["headlines"].iloc[::-1]
        st.markdown("#### 최근 뉴스 (감성 점수 −1 부정 … +1 긍정)")
        st.dataframe(pd.DataFrame({
            "시각(미국 동부)": pd.to_datetime(h["time"].astype(str), format="%Y%m%dT%H%M%S").dt.strftime("%m-%d %H:%M"),
            "감성": h["sentiment"].round(2), "제목": h["title"]}), hide_index=True, width="stretch")


# ==========================================================================
# 공통: 매매 도구 패널 (차트 + 지지/저항/추세선 + 손익비 + 1만 번 시뮬레이션)
# ==========================================================================
UP, DOWN = "#e5484d", "#3e63dd"          # 한국식: 상승 빨강 · 하락 파랑


@st.cache_data(ttl=1800, show_spinner=False)
def ohlc_cached(ticker, period="2y"):
    return tt.load_ohlc(ticker, period)


def price_chart(df, sup, res, lines, levels, days=120):
    d = df.iloc[-days:].rename_axis("date").reset_index()
    x = alt.X("date:T", title=None)
    ys = alt.Scale(zero=False)
    color = alt.condition("datum.Open <= datum.Close", alt.value(UP), alt.value(DOWN))
    tip = [alt.Tooltip("date:T", title="날짜"), alt.Tooltip("Open:Q", title="시가", format=",.2f"),
           alt.Tooltip("High:Q", title="고가", format=",.2f"), alt.Tooltip("Low:Q", title="저가", format=",.2f"),
           alt.Tooltip("Close:Q", title="종가", format=",.2f")]
    wick = alt.Chart(d).mark_rule().encode(x, alt.Y("Low:Q", scale=ys, title="가격"), alt.Y2("High:Q"), color=color)
    body = alt.Chart(d).mark_bar(size=4).encode(x, alt.Y("Open:Q", scale=ys), alt.Y2("Close:Q"), color=color, tooltip=tip)
    layers = [wick, body]
    hl = ([{"price": s["price"], "label": f"지지 {money(s['price'])} ({s['touches']}회)", "c": "#16a34a"} for s in sup] +
          [{"price": r["price"], "label": f"저항 {money(r['price'])} ({r['touches']}회)", "c": "#dc2626"} for r in res] +
          [{"price": v, "label": f"{k} {money(v)}", "c": c} for k, v, c in levels if v and np.isfinite(v)])
    if hl:
        h = pd.DataFrame(hl)
        layers.append(alt.Chart(h).mark_rule(strokeDash=[5, 4], strokeWidth=1.4).encode(
            y="price:Q", color=alt.Color("c:N", scale=None), tooltip=[alt.Tooltip("label:N", title="")]))
        layers.append(alt.Chart(h).mark_text(align="left", dx=4, dy=-6, fontSize=11).encode(
            x=alt.value(4), y="price:Q", text="label:N", color=alt.Color("c:N", scale=None)))
    if lines:
        t = pd.DataFrame([{"date": ln[k + "_date"], "price": ln[k + "_price"], "kind": ln["kind"]}
                          for ln in lines for k in ("start", "end")])
        t = t[t["date"] >= d["date"].iloc[0]]
        if not t.empty:
            layers.append(alt.Chart(t).mark_line(strokeWidth=2, color="#f59e0b").encode(
                x, y="price:Q", detail="kind:N", tooltip=[alt.Tooltip("kind:N", title="")]))
    return alt.layer(*layers).properties(height=430)


def mc_fan(df, mc, entry, target, stop):
    last = df.index[-1]
    dates = [last] + [last + pd.offsets.BDay(i) for i in range(1, mc["days"] + 1)]
    p = mc["path_pct"]
    f = pd.DataFrame({"date": dates, "q10": np.r_[entry, p[0]], "q25": np.r_[entry, p[1]],
                      "q50": np.r_[entry, p[2]], "q75": np.r_[entry, p[3]], "q90": np.r_[entry, p[4]]})
    x = alt.X("date:T", title=None)
    ys = alt.Scale(zero=False)
    b1 = alt.Chart(f).mark_area(color="#93c5fd", opacity=0.4).encode(x, alt.Y("q10:Q", scale=ys, title="가격"), y2="q90:Q")
    b2 = alt.Chart(f).mark_area(color="#3b82f6", opacity=0.4).encode(x, alt.Y("q25:Q", scale=ys), y2="q75:Q")
    m = alt.Chart(f).mark_line(color="#1d4ed8").encode(x, y="q50:Q")
    lv = pd.DataFrame([{"p": target, "l": f"목표 {money(target)}", "c": UP},
                       {"p": stop, "l": f"손절 {money(stop)}", "c": DOWN}])
    r = alt.Chart(lv).mark_rule(strokeDash=[6, 4], strokeWidth=1.6).encode(y="p:Q", color=alt.Color("c:N", scale=None))
    tx = alt.Chart(lv).mark_text(align="left", dx=4, dy=-6).encode(x=alt.value(4), y="p:Q", text="l:N",
                                                                    color=alt.Color("c:N", scale=None))
    return (b1 + b2 + m + r + tx).properties(height=300)


def trade_panel(df, name, key, avg_price=None):
    """차트·추세선·손익비·시뮬레이션을 한 번에 보여주는 패널. key: 위젯 구분용"""
    sup, res = tt.support_resistance(df)
    lines = tt.trendlines(df)
    sug = tt.suggest_levels(df)
    price = float(df["Close"].iloc[-1])
    st.markdown(f"#### {name} · {df.index[-1].date()} 종가 {money(price)}")

    c1, c2, c3, c4 = st.columns(4)
    big = price >= 1000
    fmt, nd = ("%.0f", 0) if big else ("%.2f", 2)
    step = float(10 ** max(int(np.log10(price)) - 3, 0)) if big else 0.01
    entry = c1.number_input("진입가", value=float(round(sug["entry"], nd)), format=fmt, step=step, key=f"{key}_e")
    target = c2.number_input("목표가 (익절)", value=float(round(sug["target"], nd)), format=fmt, step=step, key=f"{key}_t")
    stop = c3.number_input("손절가", value=float(round(sug["stop"], nd)), format=fmt, step=step, key=f"{key}_s")
    days = c4.slider("보유 기간(거래일)", 5, 126, 20, key=f"{key}_d",
                     help="21일 ≈ 1개월, 63일 ≈ 3개월, 126일 ≈ 6개월")
    st.caption("처음 값은 자동 제안이에요: 손절 = 가까운 지지선 바로 아래(없으면 ATR×2), "
               "목표 = 가까운 저항선 또는 손익비 2:1. 직접 바꿔도 돼요.")

    levels = [("진입", entry, "#6b7280"), ("목표", target, UP), ("손절", stop, DOWN)]
    if avg_price:
        levels.append(("내 평균단가", avg_price, "#a855f7"))
    st.altair_chart(price_chart(df, sup, res, lines, levels), width="stretch")
    st.caption("초록 점선: 지지선 · 빨간 점선: 저항선 · 주황선: 추세선 · 괄호 안은 그 가격대에 닿은 횟수")

    if lines:
        txt = []
        for ln in lines:
            status = ("위" if price >= ln["end_price"] else "아래(이탈)") if ln["kind"].startswith("상승") else \
                     ("아래" if price <= ln["end_price"] else "위(돌파)")
            txt.append(f"{ln['kind']}: 오늘 위치 {money(ln['end_price'])}, 하루 {ln['slope_pct_per_day']:+.2%} — 현재가는 선 {status}")
        st.markdown("\n".join(f"- {t}" for t in txt))

    if not (stop < entry < target):
        st.error("손절가 < 진입가 < 목표가 순서로 입력하세요.")
        return
    rr = tt.risk_reward(entry, target, stop)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("손익비", f"{rr['ratio']:.2f} : 1")
    m2.metric("목표까지", f"{rr['reward_pct']:+.1%}")
    m3.metric("손절까지", f"{rr['risk_pct']:+.1%}")
    m4.metric("손익분기 승률", f"{1 / (1 + rr['ratio']):.0%}",
              help="이 확률보다 자주 목표가에 먼저 닿아야 장기적으로 이득이에요.")

    if st.button(f"🎲 1만 번 시뮬레이션 ({days}거래일)", key=f"{key}_go", type="primary"):
        st.session_state[f"{key}_mc"] = (entry, target, stop, days,
                                         tt.monte_carlo(df, entry, target, stop, days=days, n=10_000))
    saved = st.session_state.get(f"{key}_mc")
    if saved and saved[:4] == (entry, target, stop, days):
        mc = saved[4]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("목표가 먼저 (익절)", f"{mc['p_tp']:.1%}")
        s2.metric("손절가 먼저", f"{mc['p_sl']:.1%}")
        s3.metric(f"{days}일 안에 둘 다 안 닿음", f"{mc['p_none']:.1%}")
        s4.metric("1회 평균 기대수익", f"{mc['exp_return']:+.2%}")
        edge = mc["p_tp"] - mc["breakeven_p"]
        if mc["exp_return"] > 0 and edge > 0.03:
            st.success(f"익절 확률이 손익분기({mc['breakeven_p']:.0%})보다 {edge:.0%}p 높아요. "
                       "과거 움직임이 반복된다면 평균적으로 유리한 자리예요.")
        elif mc["exp_return"] > 0:
            st.info("기대수익이 0보다 조금 크지만 차이가 작아요. 수수료·슬리피지를 고려하면 애매한 자리예요.")
        else:
            st.warning("과거 움직임 기준으로는 평균적으로 손해인 자리예요. 목표·손절 위치를 다시 생각해 보세요.")
        st.altair_chart(mc_fan(df, mc, entry, target, stop), width="stretch")
        st.caption(f"최근 1년 동안의 실제 하루 움직임(고가·저가·종가)을 무작위로 다시 뽑아 {mc['n']:,}개의 "
                   f"미래 경로를 만들었어요. 같은 날 목표와 손절에 모두 닿으면 손절로 셌어요(보수적). "
                   f"평균 소요: 익절 {mc['avg_days_tp']:.1f}일 · 손절 {mc['avg_days_sl']:.1f}일. "
                   "과거와 다른 사건(실적, 뉴스)이 생기면 결과가 달라질 수 있어요.")


# ==========================================================================
# 페이지 1: 주가 예측 (기존)
# ==========================================================================
def page_predict():
    with st.sidebar:
        mode = st.radio("무엇을 예측할까요?", ["몇 달 뒤 가격 (1~12개월)", "내일 오를지 내릴지"])
        pick = st.selectbox("종목", list(EXAMPLES))
        ticker = EXAMPLES[pick] or st.text_input(
            "종목 코드", "AAPL", help="미국: AAPL, NVDA · 한국: 005930.KS(코스피), 035720.KQ(코스닥)").strip().upper()
        demo = st.toggle("가상 데이터로 체험", help="인터넷 없이 동작을 확인할 때")
        key = st.text_input("Alpha Vantage 키 (선택)", secret_key(), type="password",
                            help="무료 발급: alphavantage.co/support/#api-key — "
                                 "몇 달 뒤 예측에는 PER·실적 성장률, 내일 예측에는 뉴스 감성을 추가해요. 미국 주식만 지원.")
        if mode.startswith("몇 달"):
            horizons = st.multiselect("예측 기간(개월)", [1, 3, 6, 12], default=[1, 3, 6])
            years = st.slider("학습에 쓸 과거 기간(년)", 8, 25, 15)
            st.caption("한 종목에 2~4분 걸려요. 같은 조건은 1시간 동안 바로 다시 보여줘요.")
        else:
            model = st.selectbox("모델", ["gb", "rf", "lr"], format_func={
                "gb": "그래디언트 부스팅 (기본)", "rf": "랜덤 포레스트", "lr": "로지스틱 회귀"}.get)
            years = st.slider("학습에 쓸 과거 기간(년)", 5, 20, 10)
            compare = st.checkbox("이벤트 정보 효과 비교", value=True)
            st.caption("한 종목에 30초~1분 걸려요.")
        go = st.button("예측 시작", type="primary", width="stretch")

    if go:
        if not demo and not ticker:
            st.error("종목 코드를 입력하세요.")
            return
        if mode.startswith("몇 달") and not horizons:
            st.error("예측 기간을 하나 이상 고르세요.")
            return
        # 결과를 기억해 두면 아래 시뮬레이션 버튼을 눌러도 예측 결과가 사라지지 않아요
        st.session_state["pred_req"] = (
            mode, ticker, years, key, demo,
            tuple(sorted(horizons)) if mode.startswith("몇 달") else (model, compare))
    req = st.session_state.get("pred_req")
    if not req:
        st.info("왼쪽에서 종목을 고르고 **예측 시작**을 누르세요.")
        st.markdown(
            "**몇 달 뒤 가격**: 1·3·6·12개월 뒤 예상 가격과 범위(50%·80%), 오를 확률을 보여주고, "
            "같은 방법이 과거에 얼마나 맞았는지 함께 검증해요.\n\n"
            "**내일 오를지 내릴지**: 다음 거래일의 상승 확률과 함께, 그 모델을 과거에 따라 했다면 "
            "어땠을지 모의 투자 결과를 보여줘요.\n\n"
            "두 경우 모두 결과 아래에서 **목표가·손절가 1만 번 시뮬레이션**을 바로 이어서 돌릴 수 있어요.")
        return
    mode, ticker, years, key, demo, extra = req
    name = "DEMO(가상)" if demo else ticker
    try:
        with st.spinner(f"{name} 데이터를 불러오고 모델을 검증하는 중… (몇 분 걸릴 수 있어요)"):
            if mode.startswith("몇 달"):
                out, log = run_forecast(ticker, years, extra, key, demo)
            else:
                out, log = run_daily(ticker, years, extra[0], key, extra[1], demo)
    except RunError as e:
        st.error(f"실행할 수 없어요: {e}")
        return
    except Exception as e:
        st.error(f"오류가 났어요: {type(e).__name__}: {e}")
        return
    show_forecast(out, name) if mode.startswith("몇 달") else show_daily(out, name)

    # ---- 같은 종목으로 1만 번 시뮬레이션 --------------------------------------
    st.divider()
    st.markdown("### 🎲 같은 종목 1만 번 시뮬레이션 — 목표가·손절가 중 어디에 먼저 닿을까")
    if mode.startswith("몇 달") and out.get("fc"):
        tip = []
        for label, (h, f) in out["fc"].items():
            q = out["price"] * np.exp(f["q"])
            tip.append(f"{label}: 50% 범위 {money(q[1])} ~ {money(q[3])} ({h}거래일)")
        st.caption("목표가·손절가를 정할 때 위 예측 범위를 참고해 보세요 — " + " · ".join(tip))
    try:
        df_sim = sp.make_demo_data(n_days=years * 252) if demo else ohlc_cached(ticker)
        if len(df_sim) < 60:
            st.info("거래 기록이 60일보다 적어서 시뮬레이션을 하기 어려워요.")
        else:
            trade_panel(df_sim, name, key=f"pred_{name}")
    except Exception as e:
        st.error(f"시뮬레이션용 가격을 불러오지 못했어요: {e}")
    with st.expander("데이터 불러오기 기록"):
        st.code(log or "(기록 없음)")


# ==========================================================================
# 페이지 2: 매매 시뮬레이터
# ==========================================================================
def page_simulator(preset=None):
    with st.sidebar:
        pick = st.selectbox("종목", list(EXAMPLES), key="sim_pick")
        ticker = EXAMPLES[pick] or st.text_input("종목 코드", "AAPL", key="sim_code").strip().upper()
    ticker = preset or ticker
    st.subheader("🎯 매매 시뮬레이터 — 추세선 · 손익비 · 1만 번 시뮬레이션")
    try:
        with st.spinner(f"{ticker} 가격 불러오는 중…"):
            df = ohlc_cached(ticker)
    except Exception as e:
        st.error(f"가격을 불러오지 못했어요: {e}")
        return
    if len(df) < 60:
        st.error("거래 기록이 60일보다 적어서 분석하기 어려워요.")
        return
    trade_panel(df, ticker, key=f"sim_{ticker}")


# ==========================================================================
# 페이지 3: 종목 스캐너
# ==========================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def scan_data(tickers):
    bar = st.progress(0.0, text="가격 데이터 받는 중…")
    data = tt.load_many(list(tickers), period="14mo",
                        progress=lambda i, n: bar.progress(min(i / max(n, 1), 1.0), text=f"가격 데이터 받는 중… {i}/{n}"))
    bar.empty()
    return data


def page_scanner():
    toss = toss_client()
    opts = {"나스닥100": "nasdaq100", "S&P 500": "sp500", "직접 입력": "custom"}
    if toss:
        opts["미국 전체 (토스 종목 목록, 오래 걸림)"] = "us_all"
    with st.sidebar:
        uni = st.radio("검색 범위", list(opts))
        custom = st.text_area("종목 코드 (쉼표로 구분)", "AAPL, NVDA, MSFT, TSLA, AMD") if opts[uni] == "custom" else ""
        setup = st.selectbox("찾을 자리", list(tt.SETUPS), format_func=lambda k: tt.SETUPS[k].split(" — ")[0])
        st.caption(tt.SETUPS[setup])
        min_price = st.number_input("최소 주가($)", 1.0, 1000.0, 5.0)
        min_vol = st.number_input("최소 하루 거래대금(백만 $)", 0.0, 5000.0, 20.0)
        days = st.slider("보유 기간(거래일)", 5, 60, 20, key="scan_days")
        go = st.button("후보 찾기", type="primary", width="stretch")
    st.subheader("🔎 종목 스캐너 — 매매 자리 후보 찾기")
    if not toss:
        st.caption("토스증권을 연결하면(내 컴퓨터에서 실행 시) 미국 전체 종목(약 6천 개)에서도 찾을 수 있어요.")
    if go:
        try:
            with st.spinner("종목 목록 불러오는 중…"):
                tickers = tt.universe(opts[uni], toss=toss, custom=custom)
            if opts[uni] == "us_all":
                st.info(f"미국 전체 {len(tickers):,}개를 확인해요. 10~20분 걸릴 수 있어요.")
            data = scan_data(tuple(tickers))
            with st.spinner("조건 확인 + 후보별 시뮬레이션 중…"):
                found = tt.scan(data, setup, min_price, min_vol * 1e6, days=days)
            st.session_state["scan"] = (found, len(tickers), len(data), setup, days)
        except Exception as e:
            st.error(f"스캔 중 오류: {type(e).__name__}: {e}")
            return
    saved = st.session_state.get("scan")
    if not saved:
        st.info("왼쪽에서 검색 범위와 찾을 자리를 고르고 **후보 찾기**를 누르세요.")
        return
    found, n_all, n_data, setup, days = saved
    st.caption(f"{n_all:,}개 중 가격을 받은 {n_data:,}개를 확인했어요 · 조건: {tt.SETUPS[setup]}")
    if found.empty:
        st.warning("지금은 조건에 맞는 종목이 없어요. 다른 자리나 범위를 골라 보세요.")
        return
    show = found.copy()
    for c in ("현재가", "진입", "손절", "목표"):
        show[c] = show[c].map(money)
    show["RSI"] = show["RSI"].round(0)
    for c in ("ATR%", "52주고가대비", "목표 먼저 확률"):
        show[c] = show[c].map(lambda v: f"{v:.0%}" if pd.notna(v) else "-")
    show["손익비"] = show["손익비"].map(lambda v: f"{v:.1f}")
    show["거래량(5일/50일)"] = show["거래량(5일/50일)"].map(lambda v: f"{v:.1f}배")
    st.dataframe(show.drop(columns="점수"), hide_index=True, width="stretch")
    st.caption(f"'목표 먼저 확률'은 후보마다 2,000번 빠르게 돌린 값이에요({days}거래일). "
               "아래에서 종목을 고르면 1만 번으로 자세히 볼 수 있어요.")
    pick = st.selectbox("자세히 볼 종목", found["종목"].tolist())
    if pick:
        trade_panel(ohlc_cached(pick), pick, key=f"scan_{pick}")


# ==========================================================================
# 페이지 4: 내 토스 계좌 (조회 전용, 내 컴퓨터에서만)
# ==========================================================================
def secret(name):
    try:
        v = st.secrets.get(name)
        if v:
            return v
    except Exception:
        pass
    return os.environ.get(name)


@st.cache_resource(show_spinner=False)
def _toss(cid, sec):
    return TossReadOnly(cid, sec)


def toss_client():
    cid, sec = secret("TOSS_CLIENT_ID"), secret("TOSS_CLIENT_SECRET")
    return _toss(cid, sec) if cid and sec else None


@st.cache_data(ttl=300, show_spinner=False)
def toss_accounts(_c, cid):
    return _c.accounts()


@st.cache_data(ttl=60, show_spinner=False)
def toss_holdings(_c, cid, seq):
    return _c.holdings(seq)


@st.cache_data(ttl=86400, show_spinner=False)
def toss_markets(_c, cid, kr_symbols):
    try:
        return {s.get("symbol"): s.get("market") for s in _c.stocks(list(kr_symbols))}
    except Exception:
        return {}


def holdings_frame(h, markets):
    rows = []
    for it in h.get("items", []):
        qty, last, avg = num(it.get("quantity")), num(it.get("lastPrice")), num(it.get("averagePurchasePrice"))
        mv = it.get("marketValue") or {}
        value_krw = num(mv.get("amount"), "krw")
        purchase_krw = num(mv.get("purchaseAmount"), "krw")
        dpl = num((it.get("dailyProfitLoss") or {}).get("amount"), "krw")
        rows.append({
            "종목": it.get("name"), "코드": it.get("symbol"), "시장": it.get("marketCountry"),
            "통화": it.get("currency"), "수량": qty, "평균단가": avg, "현재가": last,
            "평가금액(원)": value_krw, "매입금액(원)": purchase_krw,
            "수익률": last / avg - 1 if avg else np.nan,
            "평가손익(원)": value_krw - purchase_krw,
            "오늘": dpl / (value_krw - dpl) if value_krw and value_krw != dpl else np.nan,
            "yahoo": to_yahoo(it.get("symbol", ""), it.get("marketCountry"), markets.get(it.get("symbol"))),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["비중"] = df["평가금액(원)"] / df["평가금액(원)"].sum()
        df = df.sort_values("평가금액(원)", ascending=False).reset_index(drop=True)
    return df


def toss_setup_help():
    st.info("토스증권이 연결되지 않았어요. 아래 순서대로 설정하면 이 메뉴에서 내 계좌를 볼 수 있어요.")
    st.markdown("""
**⚠️ 이 기능은 반드시 내 컴퓨터에서 실행하세요.** 인터넷에 올린 공개 사이트(streamlit.app)에 키를 넣으면
링크를 아는 누구나 내 계좌 정보를 볼 수 있어요.

1. **키 발급**: 토스증권 PC 웹 → 설정 → **Open API** → `client_id`, `client_secret` 발급
2. **허용 IP 등록**: 같은 메뉴의 **허용 IP 관리**에 내 컴퓨터의 공인 IP 등록
   (네이버에서 "내 아이피"로 검색하면 나와요)
3. **키 저장**: 이 프로그램 폴더에 `.streamlit` 폴더를 만들고, 그 안에 `secrets.toml` 파일을 만들어 아래처럼 적기
```
TOSS_CLIENT_ID = "발급받은 client_id"
TOSS_CLIENT_SECRET = "발급받은 client_secret"
```
4. 터미널에서 `streamlit run app.py` 로 다시 실행

이 프로그램은 **조회만** 해요. 주문(매수·매도)은 기능 자체가 없어요.
""")


def page_toss():
    st.subheader("💼 내 토스 계좌 (조회 전용)")
    client = toss_client()
    if client is None:
        toss_setup_help()
        return
    cid = secret("TOSS_CLIENT_ID")
    try:
        accts = [a for a in toss_accounts(client, cid) if a.get("accountType") in (None, "BROKERAGE")] \
            or toss_accounts(client, cid)
    except TossError as e:
        st.error(str(e))
        return
    if not accts:
        st.warning("조회할 계좌가 없어요.")
        return
    with st.sidebar:
        acct = st.selectbox("계좌", accts, format_func=lambda a: f"{a.get('accountType', '')} ···{str(a.get('accountNo', ''))[-4:]}")
        if st.button("새로고침", width="stretch"):
            toss_holdings.clear()
    try:
        h = toss_holdings(client, cid, acct["accountSeq"])
    except TossError as e:
        st.error(str(e))
        return
    kr = tuple(sorted(it["symbol"] for it in h.get("items", []) if it.get("marketCountry") == "KR"))
    df = holdings_frame(h, toss_markets(client, cid, kr) if kr else {})
    if df.empty:
        st.info("보유 종목이 없어요.")
        return

    total_buy = num(h.get("totalPurchaseAmount"), "krw")
    total_val = num((h.get("marketValue") or {}).get("amount"), "krw")
    pl = num((h.get("profitLoss") or {}).get("amount"), "krw")
    dpl = num((h.get("dailyProfitLoss") or {}).get("amount"), "krw")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("총 평가금액", f"{total_val:,.0f}원")
    c2.metric("총 매입금액", f"{total_buy:,.0f}원")
    c3.metric("평가손익", f"{pl:+,.0f}원", f"{pl / total_buy:+.2%}" if total_buy else None)
    c4.metric("오늘 손익", f"{dpl:+,.0f}원", f"{dpl / (total_val - dpl):+.2%}" if total_val != dpl else None)

    tab1, tab2, tab3 = st.tabs(["보유 종목", "차트 · 손익비 · 시뮬레이션", "일괄 예측"])
    with tab1:
        show = df.copy()
        for c in ("평균단가", "현재가"):
            show[c] = show[c].map(money)
        for c in ("평가금액(원)", "평가손익(원)"):
            show[c] = show[c].map(lambda v: f"{v:,.0f}")
        for c in ("수익률", "오늘", "비중"):
            show[c] = show[c].map(lambda v: f"{v:+.2%}" if c != "비중" and pd.notna(v) else (f"{v:.1%}" if pd.notna(v) else "-"))
        show["수량"] = show["수량"].map(lambda v: f"{v:,.4g}")
        st.dataframe(show[["종목", "코드", "수량", "평균단가", "현재가", "평가금액(원)", "비중", "수익률",
                           "평가손익(원)", "오늘"]], hide_index=True, width="stretch")
        w = df[["종목", "비중", "수익률"]].copy()
        st.altair_chart(alt.Chart(w).mark_bar().encode(
            x=alt.X("비중:Q", axis=alt.Axis(format="%"), title="비중"),
            y=alt.Y("종목:N", sort="-x", title=None),
            color=alt.condition("datum['수익률'] >= 0", alt.value(UP), alt.value(DOWN)),
            tooltip=["종목", alt.Tooltip("비중:Q", format=".1%"), alt.Tooltip("수익률:Q", format="+.2%")]
        ).properties(height=max(160, 28 * len(w))), width="stretch")
        top = df["비중"].max()
        if top > 0.4:
            st.warning(f"한 종목 비중이 {top:.0%}예요. 한 종목에 많이 몰려 있으면 그 종목 하나에 계좌 전체가 크게 흔들려요.")
    with tab2:
        name = st.selectbox("종목", df["종목"].tolist(), key="toss_pick")
        row = df[df["종목"] == name].iloc[0]
        try:
            trade_panel(ohlc_cached(row["yahoo"]), f"{name} ({row['코드']})", key=f"toss_{row['코드']}",
                        avg_price=row["평균단가"])
        except Exception as e:
            st.error(f"차트를 불러오지 못했어요: {e}")
    with tab3:
        page_batch(df)


def page_batch(df):
    st.markdown("보유 종목마다 **1·3개월 가격 범위 예측**과 **내일 오를 확률**을 한 번에 돌려요.")
    picks = st.multiselect("종목", df["종목"].tolist(), default=df["종목"].tolist()[:5])
    c1, c2, c3 = st.columns(3)
    do_range = c1.checkbox("1·3개월 범위 예측", value=True)
    do_daily = c2.checkbox("내일 예측", value=True)
    fast = c3.checkbox("빠른 모드", value=True, help="검증 시 모델을 분기마다 다시 학습해서 약 3배 빨라요. 정확도 차이는 작아요.")
    per = (1.0 if fast else 2.5) * do_range + (0.4 if fast else 1.0) * do_daily
    st.caption(f"예상 소요: 약 {len(picks) * per:.0f}분 (한 번 돌린 종목은 1시간 동안 바로 다시 보여줘요)")
    if st.button("일괄 예측 시작", type="primary", disabled=not picks or not (do_range or do_daily)):
        rows, bar = [], st.progress(0.0)
        for i, name in enumerate(picks):
            r = df[df["종목"] == name].iloc[0]
            bar.progress(i / len(picks), text=f"{name} 예측 중… ({i + 1}/{len(picks)})")
            row = {"종목": name, "현재가": money(r["현재가"])}
            if do_range:
                try:
                    out, _ = run_forecast(r["yahoo"], 15, (1, 3), "", False, fast)
                    for label, (h, f) in out["fc"].items():
                        q = out["price"] * np.exp(f["q"])
                        row[f"{label} 예상가"] = money(q[2])
                        row[f"{label} 80% 범위"] = f"{money(q[0])} ~ {money(q[4])}"
                        row[f"{label} 오를 확률"] = "—" if out.get("mode") == "short" else f"{f['p_up']:.0%}"
                    if out.get("mode") != "short":
                        row["범위 예측 신뢰도"] = sf.verdict(out["results"]["3개월"]).split(" → ")[0][:28]
                    else:
                        row["범위 예측 신뢰도"] = "신규 상장: 범위만"
                except Exception as e:
                    row["1개월 예상가"] = f"오류: {str(e)[:30]}"
            if do_daily:
                try:
                    out, _ = run_daily(r["yahoo"], 10, "gb", "", False, False, fast)
                    row["내일 오를 확률"] = f"{out['p_up']:.0%}"
                    row["내일 예측 신뢰도"] = "낮음(AUC<0.53)" if out["res"]["auc"] < 0.53 else f"AUC {out['res']['auc']:.2f}"
                except Exception as e:
                    row["내일 오를 확률"] = f"오류: {str(e)[:30]}"
            rows.append(row)
        bar.empty()
        st.session_state["batch"] = pd.DataFrame(rows)
    if "batch" in st.session_state:
        st.dataframe(st.session_state["batch"], hide_index=True, width="stretch")
        st.caption("신뢰도가 '낮음'이거나 '단순 예측보다 낫지 않음'인 종목은 예상가보다 범위만 참고하세요. 투자 조언이 아니에요.")


# ==========================================================================
# 메뉴
# ==========================================================================
st.title("📈 AI 주가 예측")
st.caption(DISCLAIMER)
PAGES = {"📈 주가 예측": page_predict, "🎯 매매 시뮬레이터": page_simulator,
         "🔎 종목 스캐너": page_scanner, "🧪 데이트레이딩 검증실": page_daytrade, "💼 내 토스 계좌": page_toss}
with st.sidebar:
    page = st.radio("메뉴", list(PAGES), label_visibility="collapsed")
    st.divider()
PAGES[page]()
st.caption(DISCLAIMER)
