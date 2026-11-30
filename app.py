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
def run_daily(ticker, years, model, news_key, compare, demo):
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
        probs = sp.walk_forward(X, y, model)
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
def run_forecast(ticker, years, horizons, fund_key, demo):
    with captured() as log:
        df, ex = load_prices(ticker, years, demo)
        if len(df) < sf.FULL_MIN_DAYS:
            return run_short(ticker, df, list(horizons), demo), log.getvalue()
        X, dfk, ctx = sf.prepare(ticker, df, ex, years, fund_key or None, use_events=not demo)
        results, fc = sf.forecast_all(X, dfk, list(horizons))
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


# --------------------------------------------------------------------------
# 사이드바 입력
# --------------------------------------------------------------------------
st.title("📈 AI 주가 예측")
st.caption(DISCLAIMER)

with st.sidebar:
    st.header("설정")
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

if not go:
    st.info("왼쪽에서 종목을 고르고 **예측 시작**을 누르세요.")
    st.markdown(
        "**몇 달 뒤 가격**: 1·3·6·12개월 뒤 예상 가격과 범위(50%·80%), 오를 확률을 보여주고, "
        "같은 방법이 과거에 얼마나 맞았는지 함께 검증해요.\n\n"
        "**내일 오를지 내릴지**: 다음 거래일의 상승 확률과 함께, 그 모델을 과거에 따라 했다면 "
        "어땠을지 모의 투자 결과를 보여줘요.")
    st.stop()

name = "DEMO(가상)" if demo else ticker
if not demo and not ticker:
    st.error("종목 코드를 입력하세요.")
    st.stop()

try:
    with st.spinner(f"{name} 데이터를 불러오고 모델을 검증하는 중… (몇 분 걸릴 수 있어요)"):
        if mode.startswith("몇 달"):
            if not horizons:
                st.error("예측 기간을 하나 이상 고르세요.")
                st.stop()
            out, log = run_forecast(ticker, years, tuple(sorted(horizons)), key, demo)
        else:
            out, log = run_daily(ticker, years, model, key, compare, demo)
except RunError as e:
    st.error(f"실행할 수 없어요: {e}")
    st.stop()
except Exception as e:
    st.error(f"오류가 났어요: {type(e).__name__}: {e}")
    st.stop()

if mode.startswith("몇 달"):
    show_forecast(out, name)
else:
    show_daily(out, name)
with st.expander("데이터 불러오기 기록"):
    st.code(log or "(기록 없음)")
st.caption(DISCLAIMER)
