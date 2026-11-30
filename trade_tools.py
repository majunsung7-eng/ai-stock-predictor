"""
매매 도구: 지지/저항선 · 추세선 · 손익비 · 1만 번 시뮬레이션 · 종목 스캐너

• 지지/저항선   최근 고점·저점(피벗)이 여러 번 모인 가격대를 찾아 수평선으로 표시
• 추세선        최근 저점들(상승 추세선)·고점들(하락 추세선)을 잇는 직선
• 손익비        (목표가 − 진입가) ÷ (진입가 − 손절가)
• 시뮬레이션    과거 하루하루의 움직임(시가 대비 고가·저가·종가)을 무작위로 다시 뽑아
                1만 개의 미래 경로를 만들고, 목표가와 손절가 중 어디에 먼저 닿는지 셈
                (같은 날 둘 다 닿으면 보수적으로 '손절'로 처리)
• 스캐너        나스닥100 · S&P500 · 직접 입력 · (토스 연결 시) 미국 전체 종목에서
                '눌림목' · '신고가 돌파' · '과매도 반등' 조건에 맞는 후보를 찾음

주의: 확률은 과거 움직임이 비슷하게 반복된다고 가정한 계산입니다. 수익을 보장하지 않습니다.
"""
from io import StringIO

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# --------------------------------------------------------------------------
# 데이터
# --------------------------------------------------------------------------
def _flatten(df, ticker=None):
    if isinstance(df.columns, pd.MultiIndex):
        lv0 = set(df.columns.get_level_values(0))
        if "Close" in lv0:
            df = df.xs(ticker, axis=1, level=1) if ticker else df.droplevel(1, axis=1)
        else:
            df = df[ticker] if ticker else df.droplevel(0, axis=1)
    idx = pd.DatetimeIndex(df.index)
    df.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def load_ohlc(ticker, period="2y"):
    import yfinance as yf
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise ValueError(f"'{ticker}' 가격 데이터를 받지 못했어요. 종목 코드를 확인하세요.")
    return _flatten(df)


def load_many(tickers, period="1y", chunk=200, progress=None):
    """여러 종목을 묶어서 다운로드. {ticker: DataFrame}"""
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        if progress:
            progress(i, len(tickers))
        try:
            raw = yf.download(part, period=period, interval="1d", auto_adjust=True,
                              progress=False, group_by="ticker", threads=True)
        except Exception:
            continue
        if raw is None or raw.empty:
            continue
        for t in part:
            try:
                d = _flatten(raw.copy(), t) if len(part) > 1 else _flatten(raw.copy())
                if len(d) >= 60:
                    out[t] = d
            except Exception:
                pass
    if progress:
        progress(len(tickers), len(tickers))
    return out


# --------------------------------------------------------------------------
# 지표 · 지지/저항 · 추세선
# --------------------------------------------------------------------------
def atr(df, n=14):
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def pivots(df, w=5):
    """좌우 w일 중 가장 높은/낮은 날 = 피벗 고점/저점."""
    h, l = df["High"], df["Low"]
    hi = h[(h == h.rolling(2 * w + 1, center=True).max())]
    lo = l[(l == l.rolling(2 * w + 1, center=True).min())]
    return hi.dropna(), lo.dropna()


def support_resistance(df, lookback=250, max_levels=3):
    """피벗 가격들을 비슷한 가격대끼리 묶어, 많이 닿고 최근일수록 강한 가격대를 고름."""
    d = df.iloc[-lookback:]
    price = float(d["Close"].iloc[-1])
    a = float(atr(df).iloc[-1]) if len(df) > 20 else price * 0.02
    tol = max(a * 0.8, price * 0.01)
    hi, lo = pivots(d)
    pts = pd.concat([hi, lo]).sort_index()
    if pts.empty:
        return [], []
    n = len(d)
    pos = d.index.get_indexer(pts.index)
    recency = 0.5 + 0.5 * pos / max(n - 1, 1)
    clusters = []                                    # [가격합, 가중치합, 닿은 횟수, 마지막 위치]
    for p, r, ps in sorted(zip(pts.values, recency, pos)):
        if clusters and abs(p - clusters[-1][0] / clusters[-1][1]) <= tol:
            c = clusters[-1]
            c[0] += p * r; c[1] += r; c[2] += 1; c[3] = max(c[3], ps)
        else:
            clusters.append([p * r, r, 1, ps])
    levels = [{"price": c[0] / c[1], "touches": c[2], "strength": c[1] * (1 + 0.3 * (c[2] - 1)),
               "last_touch": d.index[int(c[3])]} for c in clusters]
    sup = sorted([x for x in levels if x["price"] < price * 0.998], key=lambda x: -x["strength"])[:max_levels]
    res = sorted([x for x in levels if x["price"] > price * 1.002], key=lambda x: -x["strength"])[:max_levels]
    return sorted(sup, key=lambda x: -x["price"]), sorted(res, key=lambda x: x["price"])


def trendlines(df, lookback=120):
    """최근 피벗 저점들(상승 추세선)과 고점들(하락 추세선)에 맞춘 직선.
    반환: [{kind, start_date, start_price, end_date, end_price, slope_pct_per_day}]"""
    d = df.iloc[-lookback:]
    hi, lo = pivots(d, w=4)
    out = []
    for kind, pts in (("상승 추세선(저점 연결)", lo), ("하락 추세선(고점 연결)", hi)):
        if len(pts) < 3:
            continue
        x = d.index.get_indexer(pts.index).astype(float)
        y = np.log(pts.values.astype(float))
        slope, icpt = np.polyfit(x, y, 1)
        # 저점선은 저점들 아래쪽, 고점선은 위쪽에 닿도록 평행 이동
        resid = y - (slope * x + icpt)
        icpt += resid.min() if kind.startswith("상승") else resid.max()
        if kind.startswith("상승") and slope <= 0 or kind.startswith("하락") and slope >= 0:
            continue                                  # 방향이 맞지 않으면 추세선이 아님
        x0, x1 = x.min(), len(d) - 1
        out.append({"kind": kind,
                    "start_date": d.index[int(x0)], "start_price": float(np.exp(slope * x0 + icpt)),
                    "end_date": d.index[-1], "end_price": float(np.exp(slope * x1 + icpt)),
                    "slope_pct_per_day": float(np.expm1(slope))})
    return out


# --------------------------------------------------------------------------
# 손익비 · 자동 제안
# --------------------------------------------------------------------------
def risk_reward(entry, target, stop):
    risk, reward = entry - stop, target - entry
    return {"risk": risk, "reward": reward, "ratio": reward / risk if risk > 0 else np.nan,
            "risk_pct": -risk / entry, "reward_pct": reward / entry}


def suggest_levels(df, rr=2.0):
    """진입=현재가, 손절=가까운 지지선 바로 아래(없으면 2×ATR), 목표=가까운 저항선 또는 손익비 2."""
    entry = float(df["Close"].iloc[-1])
    a = float(atr(df).iloc[-1])
    sup, res = support_resistance(df)
    stop = entry - 2 * a
    for s in sup:
        cand = s["price"] - 0.5 * a
        if entry - 4 * a <= cand <= entry - 0.8 * a:
            stop = cand
            break
    target = entry + rr * (entry - stop)
    for r in res:
        if (r["price"] - entry) / (entry - stop) >= 1.5:
            target = min(target, r["price"] - 0.2 * a)
            break
    return {"entry": entry, "target": target, "stop": stop, "atr": a}


# --------------------------------------------------------------------------
# 1만 번 시뮬레이션
# --------------------------------------------------------------------------
def monte_carlo(df, entry, target, stop, days=20, n=10_000, lookback=TRADING_DAYS, seed=42):
    """과거 하루치 움직임(전일 종가 대비 고가·저가·종가 비율)을 통째로 다시 뽑는 부트스트랩."""
    if not (stop < entry < target):
        raise ValueError("손절가 < 진입가 < 목표가 순서여야 해요.")
    d = df.iloc[-(lookback + 1):]
    pc = d["Close"].shift().iloc[1:].to_numpy()
    rH = (d["High"].iloc[1:].to_numpy() / pc)
    rL = (d["Low"].iloc[1:].to_numpy() / pc)
    rC = (d["Close"].iloc[1:].to_numpy() / pc)
    ok = np.isfinite(rH) & np.isfinite(rL) & np.isfinite(rC)
    rH, rL, rC = rH[ok], rL[ok], rC[ok]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rC), size=(n, days))
    closes = entry * np.cumprod(rC[idx], axis=1)
    prev = np.concatenate([np.full((n, 1), entry), closes[:, :-1]], axis=1)
    highs, lows = prev * rH[idx], prev * rL[idx]
    hit_tp, hit_sl = highs >= target, lows <= stop
    big = days + 1
    first_tp = np.where(hit_tp.any(1), hit_tp.argmax(1), big)
    first_sl = np.where(hit_sl.any(1), hit_sl.argmax(1), big)
    tp = first_tp < first_sl                       # 같은 날이면 손절로 (보수적)
    sl = (first_sl <= first_tp) & (first_sl < big)
    none = ~(tp | sl)
    exit_px = np.where(tp, target, np.where(sl, stop, closes[:, -1]))
    ret = exit_px / entry - 1
    exit_day = np.where(tp, first_tp, np.where(sl, first_sl, days - 1)) + 1
    pct = np.percentile(closes, [10, 25, 50, 75, 90], axis=0)
    return {
        "n": n, "days": days, "p_tp": float(tp.mean()), "p_sl": float(sl.mean()), "p_none": float(none.mean()),
        "exp_return": float(ret.mean()), "median_return": float(np.median(ret)),
        "avg_days_tp": float(exit_day[tp].mean()) if tp.any() else np.nan,
        "avg_days_sl": float(exit_day[sl].mean()) if sl.any() else np.nan,
        "none_return": float(ret[none].mean()) if none.any() else np.nan,
        "breakeven_p": (entry - stop) / (target - stop),   # 이 확률보다 높아야 이득
        "returns": ret, "path_pct": pct,
    }


# --------------------------------------------------------------------------
# 종목 목록 · 스캐너
# --------------------------------------------------------------------------
FALLBACK_US = """AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO COST NFLX AMD ADBE PEP CSCO TMUS INTC QCOM TXN
AMGN INTU AMAT ISRG HON BKNG SBUX GILD ADI MDLZ VRTX ADP REGN LRCX PANW MU KLAC SNPS CDNS MELI PYPL
ASML ABNB CRWD MAR ORLY CTAS MRVL FTNT CSX NXPI PCAR WDAY ROP ADSK CPRT DASH MNST PAYX ODFL ROST KDP
FAST EA CHTR BKR CTSH DDOG TEAM ZS IDXX GEHC EXC XEL KHC CCEP TTWO ON CDW BIIB GFS ANSS DLTR WBD
JPM V MA UNH XOM JNJ PG HD LLY MRK ABBV CVX KO WMT BAC CRM ORCL PLTR SPCX""".split()


def _wiki_table(url, col):
    from stock_predictor import http_get
    html = http_get(url, timeout=20).decode("utf-8", "ignore")
    for t in pd.read_html(StringIO(html)):
        cols = [str(c) for c in t.columns]
        hit = next((c for c in cols if c.lower() == col.lower()), None)
        if hit and len(t) > 50:
            return sorted({str(s).strip().replace(".", "-") for s in t[hit] if isinstance(s, str)})
    raise ValueError("table not found")


def universe(name, toss=None, custom=""):
    """name: nasdaq100 | sp500 | custom | us_all(토스 필요)"""
    if name == "custom":
        return [t.strip().upper() for t in custom.replace("\n", ",").split(",") if t.strip()]
    if name == "us_all":
        if toss is None:
            raise ValueError("미국 전체 종목 목록은 토스증권 연결이 필요해요.")
        syms = []
        for m in ("NASDAQ", "NYSE", "AMEX"):
            syms += [s["symbol"] for s in toss.list_stocks(m, security_type="STOCK")]
        return sorted({s.replace(".", "-") for s in syms})
    try:
        if name == "nasdaq100":
            return _wiki_table("https://en.wikipedia.org/wiki/Nasdaq-100", "Ticker")
        if name == "sp500":
            return _wiki_table("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol")
    except Exception:
        return FALLBACK_US
    raise ValueError(name)


SETUPS = {
    "pullback": "눌림목 — 상승 추세 속 단기 조정 (200일선 위, 20일선 근처, RSI 35~55)",
    "breakout": "신고가 돌파 — 52주 고가 3% 이내 + 거래량 증가",
    "oversold": "과매도 반등 — 200일선 위인데 RSI 30 미만",
}


def scan(data, setup, min_price=5.0, min_dollar_vol=20e6, quick_sims=2000, days=20, top=25):
    rows = []
    for t, df in data.items():
        if len(df) < 210:
            continue
        c, v = df["Close"], df["Volume"]
        price = float(c.iloc[-1])
        dvol = float((c * v).iloc[-20:].mean())
        if price < min_price or dvol < min_dollar_vol:
            continue
        s20, s50, s200 = (float(c.rolling(n).mean().iloc[-1]) for n in (20, 50, 200))
        r = float(rsi(c).iloc[-1])
        hi52 = float(df["High"].iloc[-252:].max())
        volr = float(v.iloc[-5:].mean() / v.iloc[-50:].mean())
        a = float(atr(df).iloc[-1])
        score = None
        if setup == "pullback" and price > s200 and s50 > s200 and -0.04 <= price / s20 - 1 <= 0.01 and 35 <= r <= 55:
            score = (s50 / s200 - 1) * 100 + (55 - r) / 4 - abs(price / s20 - 1) * 100
        elif setup == "breakout" and price >= hi52 * 0.97 and price > s50 and volr >= 1.2:
            score = volr * 3 + (price / s50 - 1) * 50
        elif setup == "oversold" and price > s200 and r < 30:
            score = (30 - r) + (price / s200 - 1) * 50
        if score is None:
            continue
        lv = suggest_levels(df)
        rows.append({"종목": t, "점수": score, "현재가": price, "RSI": r, "ATR%": a / price,
                     "52주고가대비": price / hi52 - 1, "거래량(5일/50일)": volr,
                     "진입": lv["entry"], "손절": lv["stop"], "목표": lv["target"],
                     "손익비": risk_reward(lv["entry"], lv["target"], lv["stop"])["ratio"]})
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values("점수", ascending=False).head(top).reset_index(drop=True)
    probs = []
    for _, row in out.iterrows():
        try:
            mc = monte_carlo(data[row["종목"]], row["진입"], row["목표"], row["손절"], days=days, n=quick_sims)
            probs.append(mc["p_tp"])
        except Exception:
            probs.append(np.nan)
    out["목표 먼저 확률"] = probs
    return out
