"""🧪 데이트레이딩 검증실 — 준비 → 계획 → 검증·복기 (Streamlit 화면)."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import daytrade as dt
import trade_tools as tt

UP, DOWN = "#e5484d", "#3e63dd"
INTERVAL_PERIOD = {"1m": "7d", "5m": "60d", "15m": "60d"}


@st.cache_data(ttl=600, show_spinner=False)
def intraday(ticker, interval):
    return dt.load_intraday(ticker, interval, INTERVAL_PERIOD[interval])


@st.cache_data(ttl=1800, show_spinner=False)
def daily(ticker):
    return dt.load_daily(ticker, "6mo")


@st.cache_data(ttl=3600, show_spinner=False)
def sector_of(ticker):
    import yfinance as yf
    try:
        info = yf.Ticker(ticker).info or {}
        return info.get("sector") or info.get("category")
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def catalysts(ticker):
    return dt.catalyst_check(ticker)


@st.cache_data(ttl=1800, show_spinner=False)
def screen_data(tickers):
    return tt.load_many(list(tickers), period="3mo")


@st.cache_data(show_spinner="저장된 봉으로 다시 돌리는 중…")
def run_backtest(req, setup_json, slip, comm, _df):
    return dt.backtest(_df, dt.Setup.from_json(setup_json), slip, comm)


def candles(day: pd.DataFrame, hlines=None, marks=None, upto=None, height=360):
    d = day if upto is None else day.iloc[: upto + 1]
    v = dt.add_vwap(day).iloc[: len(d)]
    src = d.reset_index()
    # 뉴욕 시각 그대로 보이도록 시간대 정보를 떼어 냄 (안 그러면 브라우저가 한국 시각으로 바꿈)
    src["t"] = pd.DatetimeIndex(src[src.columns[0]]).tz_convert(dt.NY).tz_localize(None)
    src["vwap"] = v.values
    src["up"] = src["Close"] >= src["Open"]
    base = alt.Chart(src).encode(x=alt.X("t:T", title=None, axis=alt.Axis(format="%H:%M")))
    color = alt.condition("datum.up", alt.value(UP), alt.value(DOWN))
    lo = min(d["Low"].min(), *(h[1] for h in (hlines or []))) if hlines else d["Low"].min()
    hi = max(d["High"].max(), *(h[1] for h in (hlines or []))) if hlines else d["High"].max()
    pad = (hi - lo) * 0.05
    y = alt.Y("Low:Q", title=None, scale=alt.Scale(domain=[lo - pad, hi + pad], zero=False))
    layers = [base.mark_rule().encode(y=y, y2="High:Q", color=color),
              base.mark_bar(size=4).encode(y=alt.Y("Open:Q", scale=alt.Scale(domain=[lo - pad, hi + pad], zero=False)), y2="Close:Q", color=color),
              base.mark_line(color="#f5a524", strokeDash=[4, 2]).encode(y="vwap:Q")]
    for name, val, col in hlines or []:
        h = pd.DataFrame({"y": [val], "name": [f"{name} {val:,.2f}"]})
        layers.append(alt.Chart(h).mark_rule(color=col, strokeDash=[6, 3]).encode(y="y:Q"))
        layers.append(alt.Chart(h).mark_text(align="left", dx=4, dy=-6, color=col, fontSize=11)
                      .encode(y="y:Q", x=alt.value(4), text="name:N"))
    if marks:
        m = pd.DataFrame(marks)
        m["t"] = pd.DatetimeIndex(m["t"]).tz_convert(dt.NY).tz_localize(None)
        layers.append(alt.Chart(m).mark_point(shape="triangle-up", size=120, filled=True, color="#30a46c")
                      .encode(x="t:T", y="y:Q", tooltip=["label:N"]))
    return alt.layer(*layers).properties(height=height, title="뉴욕 시각")


def r_curve(trades: pd.DataFrame):
    t = trades.dropna(subset=["R"]).reset_index(drop=True)
    if t.empty:
        return None
    d = pd.DataFrame({"매매": np.arange(1, len(t) + 1),
                      "손절 먼저(보수적)": t["R"].cumsum(), "목표 먼저(낙관적)": t["R_목표먼저"].cumsum()})
    d = d.melt("매매", var_name="가정", value_name="누적 R")
    return (alt.Chart(d).mark_line().encode(
        x="매매:Q", y="누적 R:Q",
        color=alt.Color("가정:N", scale=alt.Scale(range=[DOWN, "#aaaaaa"]), legend=alt.Legend(orient="top")))
        .properties(height=260))


def fan(rs):
    b = rs["band"]
    x = np.arange(1, b.shape[1] + 1)
    d = pd.DataFrame({"n": x, "p5": b[0], "p25": b[1], "p50": b[2], "p75": b[3], "p95": b[4]})
    base = alt.Chart(d).encode(x=alt.X("n:Q", title="앞으로의 매매 횟수"))
    return alt.layer(
        base.mark_area(opacity=0.18, color=DOWN).encode(y=alt.Y("p5:Q", title="누적 R"), y2="p95:Q"),
        base.mark_area(opacity=0.35, color=DOWN).encode(y="p25:Q", y2="p75:Q"),
        base.mark_line(color=DOWN).encode(y="p50:Q"),
        alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#888", strokeDash=[3, 3]).encode(y="y:Q"),
    ).properties(height=280)


def setup_form(s: dt.Setup) -> dt.Setup:
    c1, c2, c3 = st.columns(3)
    typ = c1.selectbox("셋업 종류", list(dt.SETUP_TYPES), index=list(dt.SETUP_TYPES).index(s.type),
                       format_func=lambda k: {"ORB": "시가 범위 돌파(ORB)", "VWAP_RECLAIM": "VWAP 되찾기", "PULLBACK": "추세 눌림"}[k])
    side = c2.selectbox("방향", ["long", "short"], index=0 if s.side == "long" else 1,
                        format_func=lambda x: "롱(오르면 이익)" if x == "long" else "숏(내리면 이익)",
                        disabled=typ != "ORB", help="숏은 ORB에서만 지원해요")
    name = c3.text_input("셋업 이름", s.name)
    st.caption(dt.SETUP_TYPES[typ])
    c1, c2, c3, c4 = st.columns(4)
    orm = c1.number_input("시가 범위(분)", 5, 60, s.or_minutes, 5, disabled=typ != "ORB")
    kb = c2.number_input("확인 봉 수(k)", 1, 10, s.k_bars, disabled=typ == "ORB")
    earliest = c3.text_input("신호 시작 시각", s.earliest)
    latest = c4.text_input("새 진입 마감 시각", s.latest)
    c1, c2, c3, c4 = st.columns(4)
    tr = c1.number_input("목표(R배수)", 0.5, 10.0, float(s.target_r), 0.5)
    te = c2.text_input("시간 청산 시각", s.time_exit)
    chase = c3.number_input("추격 한도(R)", 0.0, 2.0, float(s.max_chase_r), 0.1,
                            help="신호가보다 이만큼(위험의 배수) 넘게 비싸게 열리면 진입을 포기해요")
    mrp = c4.number_input("최소 손절폭(%)", 0.0, 5.0, s.min_risk_pct * 100, 0.1) / 100
    notes = st.text_input("메모 (왜 이 셋업이 통할 거라고 보는지)", s.notes)
    d = {**s.__dict__, "type": typ, "side": side if typ == "ORB" else "long", "name": name, "or_minutes": int(orm),
         "k_bars": int(kb), "earliest": earliest, "latest": latest, "target_r": float(tr), "time_exit": te,
         "max_chase_r": float(chase), "min_risk_pct": float(mrp), "notes": notes}
    return dt.Setup(**d)


def page_daytrade():
    st.header("🧪 데이트레이딩 검증실")
    st.info("**들어가기 전에 매매를 시험해 보는 곳**이에요. 무엇을 사라고 알려 주지 않고, 주문도 넣지 않아요. "
            "과거에 잘 맞았던 셋업도 앞으로 돈을 번다는 보장은 없어요.")

    with st.sidebar:
        st.subheader("검증할 종목")
        ticker = st.text_input("미국 종목·ETF", "SPY", key="dt_ticker").strip().upper()
        interval = st.selectbox("봉 간격", list(INTERVAL_PERIOD), index=1, key="dt_iv",
                                help="1분봉은 최근 7일, 5·15분봉은 최근 60일까지 받아져요 (Yahoo 제한)")
        demo = st.toggle("가짜 데이터로 연습", value=False, key="dt_demo")
        go = st.button("데이터 불러오기", type="primary", width="stretch", key="dt_go")
    if go:
        st.session_state["dt_req"] = (ticker, interval, demo)
    req = st.session_state.get("dt_req")
    if not req:
        st.markdown("왼쪽에서 종목을 고르고 **데이터 불러오기**를 누르세요.\n\n"
                    "- **① 준비**: 데이터가 쓸 만한지, 시장·섹터보다 강한지, 실적 발표가 가까운지, 오늘 볼 만한 종목\n"
                    "- **② 계획**: 내 셋업을 버전으로 저장, 신호가와 실제 체결가 구분, 손절·목표·시간 청산, 수량, 동시 노출 한도\n"
                    "- **③ 검증·복기**: 저장된 봉으로 다시 돌려 보기(손절 먼저/목표 먼저 둘 다), 한 봉씩 연습, 체결 비용, "
                    "매매 일지 가져오기, 앞으로의 자산 흩어짐, 계속·수정·중지·폐기 판정")
        return
    ticker, interval, demo = req
    try:
        with st.spinner("분봉 받는 중…"):
            df = dt.demo_intraday(60 if interval != "1m" else 7) if demo else intraday(ticker, interval)
    except Exception as e:  # noqa: BLE001
        st.error(f"데이터를 못 받았어요: {e}")
        return
    name = "가짜 데이터" if demo else ticker
    days = dt.sessions(df)
    if demo:
        st.warning("가짜 데이터예요. 여기서 나온 성적은 연습용일 뿐 아무 의미가 없어요.")

    if "dt_setup" not in st.session_state:
        st.session_state["dt_setup"] = dt.Setup()
    tab1, tab2, tab3 = st.tabs(["① 준비 (장 시작 전)", "② 계획 (매매 순간)", "③ 검증·복기 (장 마감 후)"])

    # ------------------------------------------------------------------ ① 준비
    with tab1:
        st.subheader("데이터 점검 — 이 데이터로 판단해도 될까?")
        q = dt.data_quality(df)
        icon = {"사용 가능": "✅", "주의": "⚠️", "사용 비추천": "❌"}[q["verdict"]]
        c = st.columns(5)
        c[0].metric("판정", f"{icon} {q['verdict']}")
        c[1].metric("거래일", q["days"])
        c[2].metric("봉 간격", f"{q['interval_min']}분")
        c[3].metric("빠진 봉", f"{q['missing_pct']:.1%}")
        c[4].metric("마지막 봉", q["last"][5:16])
        for i in q["issues"]:
            st.warning(i)
        if q["half_days"]:
            st.caption(f"반일장 {q['half_days']}일은 정상으로 봤어요.")
        if q["live_today"]:
            st.caption("오늘 장이 진행 중이라 오늘 봉 수는 점검에서 뺐어요. 시각은 모두 뉴욕 기준이에요.")

        st.subheader("시장·섹터 대비 강도와 실적 일정")
        if demo:
            st.caption("가짜 데이터에서는 건너뛰어요.")
        elif st.button("상대강도·실적 확인", key="dt_rs"):
            with st.spinner("일봉과 실적 일정 확인 중…"):
                sec_name = sector_of(ticker)
                etf = dt.SECTOR_ETF.get(sec_name or "", None)
                closes = {}
                for t in [ticker, etf, "SPY"]:
                    if t and t not in closes:
                        try:
                            closes[t] = daily(t)["Close"]
                        except Exception:  # noqa: BLE001
                            pass
                if ticker in closes:
                    tbl = dt.returns_table(closes)
                    st.dataframe(tbl.style.format("{:+.2%}"), width="stretch")
                    st.caption(f"섹터: {sec_name or '알 수 없음'} → 비교 ETF {etf or '없음'}")
                    for n in dt.relative_strength(tbl, ticker, etf):
                        st.write("- " + n)
                cat = catalysts(ticker)
                st.write(f"**다음 실적 발표:** {cat['next'] or '확인 안 됨'}"
                         + (f" ({cat['days_to_next']}거래일 뒤)" if cat["days_to_next"] is not None else ""))
                if cat["warning"]:
                    st.warning(cat["warning"])

        with st.expander("🔎 오늘 볼 만한 종목 찾기 (갭·상대거래량·변동성)"):
            st.caption("매수 추천이 아니라 '움직임이 있어서 셋업이 나올 수 있는' 종목 목록이에요. 최근 거래일 일봉 기준.")
            c1, c2, c3, c4 = st.columns(4)
            uni = c1.selectbox("대상", ["nasdaq100", "sp500", "custom"],
                               format_func=lambda x: {"nasdaq100": "나스닥 100", "sp500": "S&P 500", "custom": "직접 입력"}[x])
            min_gap = c2.number_input("최소 갭(%)", 0.0, 20.0, 2.0, 0.5) / 100
            min_rvol = c3.number_input("최소 상대거래량", 0.5, 10.0, 1.5, 0.1)
            min_dv = c4.number_input("최소 거래대금($M)", 0.0, 500.0, 20.0, 5.0) * 1e6
            custom = st.text_input("직접 입력 (쉼표로 구분)", "TSLA, NVDA, AMD, PLTR, SOFI") if uni == "custom" else ""
            if st.button("찾기", key="dt_screen"):
                with st.spinner("일봉 받는 중… (S&P 500은 1분 정도)"):
                    tick = tt.universe(uni, custom=custom)
                    data = screen_data(tuple(tick))
                    res = dt.day_screen(data, min_dollar_vol=min_dv, min_gap=min_gap, min_rvol=min_rvol)
                if res.empty:
                    st.info("조건에 맞는 종목이 없어요. 조건을 낮춰 보세요.")
                else:
                    st.dataframe(res.drop(columns="점수").style.format(
                        {"종가": "{:,.2f}", "갭": "{:+.1%}", "시가 이후": "{:+.1%}", "상대거래량": "{:.1f}배",
                         "ATR%": "{:.1%}", "평균 거래대금($M)": "{:,.0f}"}), hide_index=True, width="stretch")

    # ------------------------------------------------------------------ ② 계획
    with tab2:
        st.subheader("내 셋업 (버전으로 관리)")
        cur: dt.Setup = st.session_state["dt_setup"]
        st.caption(f"현재: **{cur.name} v{cur.version}**" + (f" · 변경 기록: {' / '.join(cur.changelog)}" if cur.changelog else ""))
        with st.form("dt_setup_form"):
            new = setup_form(cur)
            change = st.text_input("무엇을 바꿨나요? (새 버전 기록용)", "")
            if st.form_submit_button("저장 (바뀐 게 있으면 버전 +1)"):
                changed = {k: v for k, v in new.__dict__.items()
                           if k not in ("version", "changelog") and getattr(cur, k) != v}
                if changed:
                    st.session_state["dt_setup"] = new.bumped(change or ", ".join(changed))
                st.rerun()
        c1, c2 = st.columns(2)
        c1.download_button("셋업 파일 저장(JSON)", cur.to_json(), f"{cur.name}_v{cur.version}.json", "application/json")
        up = c2.file_uploader("셋업 파일 불러오기", type="json", key="dt_setup_up", label_visibility="collapsed")
        if up is not None and st.session_state.get("dt_setup_loaded") != up.name:
            st.session_state["dt_setup"] = dt.Setup.from_json(up.getvalue().decode())
            st.session_state["dt_setup_loaded"] = up.name
            st.rerun()

        st.subheader("최근 거래일에 이 셋업이 나왔나?")
        last = days[-1]
        sigs = dt.find_signals(last, cur)
        hl = []
        if cur.type == "ORB":
            m = last.index.hour * 60 + last.index.minute
            o = last[m < dt.OPEN_MIN + cur.or_minutes]
            if len(o):
                hl += [("범위 고가", o["High"].max(), "#888"), ("범위 저가", o["Low"].min(), "#888")]
        default = {"side": cur.side, "trigger": float(last["Close"].iloc[-1]), "stop": float(last["Close"].iloc[-1] * 0.99), "next_open": None}
        if sigs:
            s0 = sigs[0]
            i = s0["i"]
            st.success(f"{last.index[i].strftime('%m-%d %H:%M')} 봉에서 신호 — {s0['why']}")
            default = {"side": s0["side"], "trigger": float(s0["trigger"]), "stop": float(s0["stop"]),
                       "next_open": float(last["Open"].iloc[i + 1]) if i + 1 < len(last) else None}
            marks = [{"t": last.index[i], "y": float(last["Low"].iloc[i]), "label": s0["why"]}]
        else:
            st.info(f"{last.index[0].date()}에는 신호가 없었어요. 아래 계산기에 직접 넣어 볼 수 있어요.")
            marks = None
        st.altair_chart(candles(last, hl, marks), width="stretch")
        st.caption("주황 점선 = VWAP(그날 거래량 가중 평균가)")

        st.subheader("진입 계획 — 신호가 ≠ 실제 체결가")
        c1, c2, c3, c4, c5 = st.columns(5)
        side = c1.selectbox("방향", ["long", "short"], index=0 if default["side"] == "long" else 1, key="dt_p_side",
                            format_func=lambda x: "롱" if x == "long" else "숏")
        trig = c2.number_input("신호가", value=default["trigger"], format="%.2f", key=f"dt_p_trig_{default['trigger']}")
        stop = c3.number_input("손절가(무효화)", value=default["stop"], format="%.2f", key=f"dt_p_stop_{default['stop']}",
                               help="이 가격에 닿으면 '내 생각이 틀렸다'는 뜻인 자리")
        nxt = c4.number_input("다음 봉 시가(모르면 0)", value=default["next_open"] or 0.0, format="%.2f",
                              key=f"dt_p_nxt_{default['next_open']}")
        slip = c5.number_input("미끄러짐(bp)", 0.0, 100.0, 5.0, 1.0, key="dt_p_slip", help="1bp = 0.01%")
        plan = dt.plan_trade(side, trig, stop, cur.target_r, slip, next_open=nxt or None, max_chase_r=cur.max_chase_r)
        if not plan.get("risk_per_share"):
            st.error(plan["why"])
        else:
            if not plan["ok"]:
                st.error("❌ " + plan["why"])
            c = st.columns(5)
            c[0].metric("예상 체결가", f"{plan['entry']:,.2f}", f"추격 {plan['chase_r']:.2f}R", delta_color="inverse")
            c[1].metric("주당 위험", f"{plan['risk_per_share']:,.2f}")
            for k, (lab, val) in enumerate(list(plan["targets"].items())[:3]):
                c[2 + k].metric(f"목표 {lab}", f"{val:,.2f}")
            st.caption(f"시간 청산: {cur.time_exit}에 남아 있으면 무조건 정리. 새 진입은 {cur.latest}까지.")

            st.markdown("**수량 계산**")
            c1, c2, c3, c4, c5 = st.columns(5)
            acct = c1.number_input("계좌 금액($)", 100.0, 1e8, 10_000.0, 1000.0, key="dt_acct")
            rp = c2.number_input("한 번에 걸 위험(%)", 0.1, 5.0, 0.5, 0.1, key="dt_rp",
                                 help="손절되면 계좌의 몇 %를 잃을지. 보통 0.25~1%")
            mpp = c3.number_input("최대 비중(%)", 1.0, 400.0, 25.0, 5.0, key="dt_mpp")
            bp = c4.number_input("매수 가능 금액($, 0=무시)", 0.0, 1e8, 0.0, 1000.0, key="dt_bp")
            frac = c5.toggle("소수점 주문", False, key="dt_frac")
            ps = dt.position_size(acct, rp, plan["entry"], stop, mpp, bp or None, frac)
            c = st.columns(4)
            c[0].metric("수량", f"{ps['shares']:,}")
            c[1].metric("투입 금액", f"${ps.get('position_value', 0):,.0f}")
            c[2].metric("손절 시 손실", f"${ps.get('risk_dollars', 0):,.0f}", f"{ps.get('risk_pct_actual', 0):.2f}%", delta_color="off")
            c[3].metric("수량을 정한 한도", ps.get("limited_by", "-"))
            if ps["why"]:
                st.warning(ps["why"])

        st.subheader("동시 노출 점검")
        st.caption("지금 들고 있거나 들어갈 포지션을 적어 보세요. 한도를 넘으면 경고해요.")
        if "dt_pos" not in st.session_state:
            st.session_state["dt_pos"] = pd.DataFrame(
                {"종목": ["AAPL", "MSFT"], "방향": ["long", "long"], "진입가": [230.0, 420.0],
                 "손절가": [227.0, 414.0], "수량": [10, 5], "섹터": ["Tech", "Tech"]})
        pos = st.data_editor(st.session_state["dt_pos"], num_rows="dynamic", width="stretch", key="dt_pos_ed")
        c1, c2, c3, c4 = st.columns(4)
        lim_r = c1.number_input("합계 위험 한도(%)", 0.5, 20.0, 3.0, 0.5, key="dt_lr")
        lim_n = c2.number_input("동시 포지션 한도", 1, 20, 4, key="dt_ln")
        lim_g = c3.number_input("총 노출 한도(%)", 10.0, 400.0, 100.0, 10.0, key="dt_lg")
        lim_s = c4.number_input("같은 섹터 한도", 1, 10, 2, key="dt_ls")
        ex = dt.exposure_check(pos, st.session_state.get("dt_acct", 10_000.0), lim_r, lim_n, lim_g, lim_s)
        c = st.columns(2)
        c[0].metric("합계 위험", f"{ex['total_risk_pct']:.2f}%")
        c[1].metric("총 노출", f"{ex['gross_pct']:.0f}%")
        if ex["violations"]:
            for v in ex["violations"]:
                st.error(v)
        elif len(ex["table"]):
            st.success("한도 안이에요.")

    # ------------------------------------------------------------------ ③ 검증·복기
    with tab3:
        cur = st.session_state["dt_setup"]
        st.subheader(f"저장된 봉으로 다시 돌려 보기 — {cur.name} v{cur.version}")
        c1, c2, c3 = st.columns(3)
        slip = c1.number_input("미끄러짐(bp)", 0.0, 100.0, 5.0, 1.0, key="dt_bt_slip")
        comm = c2.number_input("주당 수수료($)", 0.0, 0.1, 0.0, 0.001, format="%.3f", key="dt_bt_comm")
        trades = run_backtest(req, cur.to_json(), slip, comm, df)
        c3.metric("검증한 기간", f"{len(days)}거래일")
        s1, s2 = dt.summarize(trades, "R"), dt.summarize(trades, "R_목표먼저")
        if s1.get("n", 0) == 0:
            st.info(f"{len(days)}일 동안 진입한 매매가 없어요. 셋업 조건이나 시각을 확인하세요.")
        else:
            c = st.columns(6)
            c[0].metric("매매 수", s1["n"], f"진입 포기 {s1['skipped']}", delta_color="off")
            c[1].metric("승률", f"{s1['win_rate']:.0%}")
            c[2].metric("평균(손절 먼저)", f"{s1['avg_R']:+.2f}R")
            c[3].metric("평균(목표 먼저)", f"{s2['avg_R']:+.2f}R")
            c[4].metric("최대 낙폭", f"{s1['max_dd_R']:.1f}R")
            c[5].metric("애매한 봉", s1["ambiguous"], help="한 봉 안에서 손절가·목표가를 둘 다 건드린 횟수")
            st.caption("R = 처음 정한 위험 1단위. +2R이면 손절 시 잃을 돈의 2배를 번 것. "
                       "'손절 먼저'가 보수적인 기준이에요.")
            ch = r_curve(trades)
            if ch is not None:
                st.altair_chart(ch, width="stretch")

            verdict, why = dt.strategy_decision(s1, s2)
            badge = {"계속": "🟢", "계속 (표본 부족)": "🟡", "수정": "🟠", "중지": "🔴", "폐기": "⛔"}.get(verdict, "⚪")
            st.markdown(f"### 판정: {badge} {verdict}")
            for w in why:
                st.write("- " + w)
            if demo:
                st.caption("가짜 데이터라 이 판정은 연습용이에요.")

            fr = dt.fill_review(trades)
            if fr["n"]:
                st.markdown("**체결 비용 점검**")
                c = st.columns(4)
                c[0].metric("진입 미끄러짐 중앙값", f"{fr['entry_slip_bps_med']:.1f}bp")
                c[1].metric("상위 10% 미끄러짐", f"{fr['entry_slip_bps_p90']:.1f}bp")
                c[2].metric("추격 중앙값", f"{fr['chase_R_med']:.2f}R")
                c[3].metric("추격 한도로 포기", f"{fr['skipped_chase']}번")
                st.caption("신호가와 실제 체결가의 차이예요. 추격이 클수록 같은 손절가라도 위험이 커지고 손익비가 나빠져요.")

            with st.expander("매매 하나하나 보기"):
                fmt = {k: "{:,.2f}" for k in ("신호가", "손절가", "진입가", "목표가", "청산가")}
                fmt.update({"R": "{:+.2f}", "R_손절먼저": "{:+.2f}", "R_목표먼저": "{:+.2f}", "추격(R)": "{:.2f}"})
                st.dataframe(trades.style.format(fmt, na_rep="-"), hide_index=True, width="stretch")
                st.download_button("CSV로 저장", trades.to_csv(index=False).encode("utf-8-sig"),
                                   f"replay_{name}_{cur.name}_v{cur.version}.csv", "text/csv")

            st.subheader("앞으로 100번 더 하면? — 결과 재표집")
            n_ahead = st.slider("앞으로의 매매 횟수", 20, 500, 100, 10, key="dt_rs_n")
            rs = dt.resample_equity(trades["R"].values, n_ahead)
            if rs["ok"]:
                st.altair_chart(fan(rs), width="stretch")
                c = st.columns(4)
                c[0].metric("결국 손해일 확률", f"{rs['p_loss']:.0%}")
                c[1].metric("가운데 결과", f"{rs['final_pct'][1]:+.1f}R")
                c[2].metric("10R 이상 깨질 확률", f"{rs['p_dd10']:.0%}")
                c[3].metric("20R 이상 깨질 확률", f"{rs['p_dd20']:.0%}")
                st.caption("지금까지의 결과를 무작위로 다시 섞은 1만 개의 경로예요. 진한 띠 50%, 연한 띠 90%. "
                           "과거와 같은 분포라는 가정일 뿐 예측이 아니에요. 표본이 적으면 띠가 실제보다 좁게 보여요.")

        st.subheader("한 봉씩 연습 — 미래를 가리고 결정해 보기")
        if len(days) < 2:
            st.info("연습하려면 이틀 이상의 데이터가 필요해요.")
        else:
            dates = [str(d.index[0].date()) for d in days]
            pick = st.selectbox("연습할 날", dates[::-1], key="dt_rh_day")
            day = days[dates.index(pick)]
            k = f"dt_rh_{pick}"
            stt = st.session_state.setdefault(k, {"i": min(6, len(day) - 2), "trade": None})
            c = st.columns(5)
            if c[0].button("⏭ 다음 봉", key=k + "n", disabled=stt["trade"] is not None):
                stt["i"] = min(stt["i"] + 1, len(day) - 2)
            if c[1].button("⏩ 6봉", key=k + "f", disabled=stt["trade"] is not None):
                stt["i"] = min(stt["i"] + 6, len(day) - 2)
            i = stt["i"]
            lowk = float(day["Low"].iloc[max(0, i - 2): i + 1].min())
            highk = float(day["High"].iloc[max(0, i - 2): i + 1].max())
            if c[2].button("🔺 롱 진입", key=k + "l", disabled=stt["trade"] is not None):
                stt["trade"] = ("long", i + 1, lowk)
            if c[3].button("🔻 숏 진입", key=k + "s", disabled=stt["trade"] is not None):
                stt["trade"] = ("short", i + 1, highk)
            if c[4].button("↺ 처음부터", key=k + "r"):
                st.session_state[k] = {"i": min(6, len(day) - 2), "trade": None}
                st.rerun()
            if stt["trade"] is None:
                st.altair_chart(candles(day, upto=i), width="stretch")
                st.caption(f"{day.index[i].strftime('%H:%M')} 봉까지 보여요. 진입하면 다음 봉 시가에 들어가고, "
                           f"손절은 최근 3봉 반대편 끝(롱 {lowk:,.2f} / 숏 {highk:,.2f}), 목표 {cur.target_r}R, {cur.time_exit} 시간 청산이에요.")
            else:
                sd, ie, stp = stt["trade"]
                p = dt.plan_trade(sd, float(day["Close"].iloc[ie - 1]), stp, cur.target_r, 5.0,
                                  next_open=float(day["Open"].iloc[ie]), max_chase_r=99)
                if not p.get("risk_per_share"):
                    st.error(p["why"])
                else:
                    r = dt.replay_trade(day, ie, sd, p["entry"], stp, p["target"], cur.time_exit)
                    st.altair_chart(candles(day, [("진입", p["entry"], "#30a46c"), ("손절", stp, DOWN if sd == "short" else UP),
                                                  ("목표", p["target"], "#30a46c")]), width="stretch")
                    st.markdown(f"**결과: {r['reason']} → {r['R']:+.2f}R** (진입 {p['entry']:,.2f}, 청산 {r['exit']:,.2f}, {r['exit_time'][11:16]})")
                    if r["ambiguous"]:
                        st.caption(f"같은 봉에서 목표도 건드렸어요. 목표가 먼저였다면 {r['R_target_first']:+.2f}R.")

        st.subheader("매매 일지 — 체결 내역 가져오기")
        st.caption("Alpaca 체결 내역 CSV(symbol, side, qty/filled_qty, price/filled_avg_price, filled_at)나 "
                   "같은 열이 있는 아무 CSV(종목, 구분, 수량, 체결가, 체결시각)를 올리면 매수·매도를 짝지어 매매별 손익을 정리해요.")
        f = st.file_uploader("체결 내역 CSV", type="csv", key="dt_fills")
        if f is not None:
            try:
                fills = dt.import_fills(f.getvalue())
                rt = dt.round_trips(fills)
            except Exception as e:  # noqa: BLE001
                st.error(str(e))
            else:
                if rt.empty:
                    st.info(f"체결 {len(fills)}건을 읽었지만 짝이 맞는 매매(진입+청산)가 없어요.")
                else:
                    pnl = rt["손익($)"]
                    c = st.columns(5)
                    c[0].metric("매매 수", len(rt))
                    c[1].metric("승률", f"{(pnl > 0).mean():.0%}")
                    c[2].metric("총 손익", f"${pnl.sum():,.2f}")
                    c[3].metric("평균 이익 / 평균 손실",
                                f"${pnl[pnl > 0].mean() if (pnl > 0).any() else 0:,.0f} / ${pnl[pnl <= 0].mean() if (pnl <= 0).any() else 0:,.0f}")
                    c[4].metric("평균 보유", f"{rt['보유(분)'].mean():.0f}분" if rt["보유(분)"].notna().any() else "-")
                    st.dataframe(rt.style.format({"진입가": "{:,.2f}", "청산가": "{:,.2f}", "손익($)": "{:+,.2f}", "보유(분)": "{:.0f}"}),
                                 hide_index=True, width="stretch")
                    by = rt.groupby("종목")["손익($)"].agg(["count", "sum", "mean"]).rename(columns={"count": "건수", "sum": "합계", "mean": "평균"})
                    st.dataframe(by.style.format({"합계": "{:+,.2f}", "평균": "{:+,.2f}"}), width="stretch")

        with st.expander("⏱️ 기간을 정한 모의 매매 (실시간)"):
            st.markdown("과거 데이터 검증을 통과하면, 실제 돈을 넣기 전에 **정해진 기간(예: 2주) 동안 모의 매매**로 확인하세요.\n\n"
                        "1. 시작 전에 셋업 버전, 기간, 목표 매매 수, 중단 조건(예: −5R)을 적어 둬요.\n"
                        "2. 기간 중에는 셋업을 바꾸지 않아요. 바꾸면 새 버전으로 처음부터 다시 해요.\n"
                        "3. 끝나면 체결 내역을 위 **매매 일지**에 올리고, 과거 검증 성적과 비교해요.\n\n"
                        "전에 드린 `paper-bots`(시세 수집·모의 장부·청산 감시)가 이 단계용이에요.")
