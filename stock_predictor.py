#!/usr/bin/env python3
"""
AI Stock Predictor
==================
Trains a machine-learning model on a stock's price history plus market events
(earnings, Fed decisions, news headlines) and predicts whether the price will
go UP or DOWN on the next trading day.

Feature groups
  • Technical   returns, moving averages, RSI, MACD, Bollinger Bands, volatility, volume
  • Earnings    days since / until earnings, last EPS surprise, last earnings-day reaction
                (Yahoo Finance)
  • Fed         days since / until FOMC decisions, Fed funds target rate and its recent
                changes (St. Louis Fed FRED), plus Treasury yields and VIX
  • News        daily headline sentiment and news volume for the stock
                (Alpha Vantage News & Sentiment API, free key, optional)

Every event is placed on the first trading day on which it was actually
public (for example, earnings released after the close count from the next
day), so the model never sees information before it existed.

Usage
  pip install yfinance scikit-learn pandas numpy matplotlib
  python stock_predictor.py AAPL
  python stock_predictor.py NVDA --news-key YOUR_ALPHA_VANTAGE_KEY
  python stock_predictor.py MSFT --compare          # with vs. without event features
  python stock_predictor.py 005930.KS               # Samsung (Korean market hours handled)
  python stock_predictor.py AAPL --csv prices.csv   # your own prices, events still fetched
  python stock_predictor.py --demo                  # synthetic data, no internet needed

  Free Alpha Vantage key: https://www.alphavantage.co/support/#api-key
  (or set the environment variable ALPHAVANTAGE_API_KEY)

DISCLAIMER: Educational project, not financial advice. Daily stock moves are
close to random; even good models are usually right only slightly more than
50% of the time, and trading costs can wipe out a small edge.
"""

import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore")

TRADING_DAYS = 252
US_TZ = "America/New_York"

# FOMC policy decision days (last day of each meeting), from federalreserve.gov.
# Statements are released at 2:00 pm ET. The cancelled 18 Mar 2020 meeting is
# omitted. Add new dates here once the Fed confirms them.
FOMC_SCHEDULED = """
2015-01-28 2015-03-18 2015-04-29 2015-06-17 2015-07-29 2015-09-17 2015-10-28 2015-12-16
2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14
2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13
2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09
2027-01-27 2027-03-17 2027-04-28 2027-06-09 2027-07-28
""".split()
# Emergency rate cuts (announcement time, ET). Not known in advance, so they
# count for "days since a Fed decision" but never for "days until".
FOMC_UNSCHEDULED = ["2020-03-03 10:00", "2020-03-15 17:00"]


# --------------------------------------------------------------------------
# Exchange hours (so events are dated by when that market could react)
# --------------------------------------------------------------------------
@dataclass
class Exchange:
    tz: str
    close_min: int          # local closing time, minutes after midnight
    is_us: bool


EXCHANGES = {
    "":   (US_TZ, "16:00"),
    "KS": ("Asia/Seoul", "15:30"), "KQ": ("Asia/Seoul", "15:30"),
    "T":  ("Asia/Tokyo", "15:30"), "HK": ("Asia/Hong_Kong", "16:00"),
    "SS": ("Asia/Shanghai", "15:00"), "SZ": ("Asia/Shanghai", "15:00"),
    "TW": ("Asia/Taipei", "13:30"), "L": ("Europe/London", "16:30"),
    "DE": ("Europe/Berlin", "17:30"), "PA": ("Europe/Paris", "17:30"),
    "TO": ("America/Toronto", "16:00"), "AX": ("Australia/Sydney", "16:00"),
}


def exchange_for(ticker):
    suffix = ticker.rsplit(".", 1)[-1].upper() if ticker and "." in ticker else ""
    if suffix not in EXCHANGES:
        print(f"Note: unknown exchange suffix '.{suffix}', assuming US market hours.")
        suffix = ""
    tz, hm = EXCHANGES[suffix]
    h, m = map(int, hm.split(":"))
    return Exchange(tz, h * 60 + m, suffix == "")


# --------------------------------------------------------------------------
# 1. Price data
# --------------------------------------------------------------------------
def _clean_index(df):
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def load_yahoo(ticker, years, ex):
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("yfinance is not installed. Run:  pip install yfinance")
    df = yf.download(ticker, period=f"{years}y", interval="1d",
                     auto_adjust=True, progress=False)
    if df is None or df.empty:
        sys.exit(f"No data returned for '{ticker}'. Check the ticker symbol.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = _clean_index(df[["Open", "High", "Low", "Close", "Volume"]].dropna())

    # Drop today's bar if that market hasn't closed yet (its prices are still moving).
    now = pd.Timestamp.now(tz=ex.tz)
    if df.index[-1].date() == now.date() and now.hour * 60 + now.minute < ex.close_min + 20:
        print("Market is still open: ignoring today's unfinished price bar.")
        df = df.iloc[:-1]
    return df


def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().capitalize() for c in df.columns]
    if "Adj close" in df.columns:
        df["Close"] = df["Adj close"]
    df["Date"] = pd.to_datetime(df["Date"])
    return _clean_index(df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].dropna())


def make_demo_data(n_days=2500, seed=7):
    """Synthetic price series (random walk with drift + changing volatility)."""
    rng = np.random.default_rng(seed)
    vol = 0.015 * np.exp(np.cumsum(rng.normal(0, 0.05, n_days)) * 0.1)
    close = 100 * np.exp(np.cumsum(0.0004 + vol * rng.standard_normal(n_days)))
    open_ = close * (1 + rng.normal(0, 0.003, n_days))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n_days)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n_days)))
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                         "Volume": rng.lognormal(15, 0.4, n_days)}, index=idx)


# --------------------------------------------------------------------------
# 2. Technical features
# --------------------------------------------------------------------------
def rsi(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def build_features(df):
    f = pd.DataFrame(index=df.index)
    c, v = df["Close"], df["Volume"]
    ret = c.pct_change()
    for lag in range(1, 6):
        f[f"ret_lag{lag}"] = ret.shift(lag - 1)
    for n in (5, 10, 20):
        f[f"mom_{n}"] = c.pct_change(n)
    for n in (5, 10, 20, 50, 200):
        f[f"sma_ratio_{n}"] = c / c.rolling(n).mean() - 1
    for n in (10, 20):
        f[f"vol_{n}"] = ret.rolling(n).std()
    f["rsi_14"] = rsi(c, 14)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd"] = macd / c
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pctb"] = (c - (mid - 2 * sd)) / (4 * sd)
    f["hl_range"] = (df["High"] - df["Low"]) / c
    f["oc_change"] = (c - df["Open"]) / df["Open"]
    f["vol_change"] = v.pct_change().clip(-5, 5)
    f["vol_ratio_20"] = v / v.rolling(20).mean()
    f["day_of_week"] = df.index.dayofweek
    return f.replace([np.inf, -np.inf], np.nan)


# --------------------------------------------------------------------------
# 3. Event features: earnings, Fed, news
# --------------------------------------------------------------------------
def trading_calendar(index, ahead=130):
    """History's trading days plus approximate future weekdays (for 'days until')."""
    return index.append(pd.bdate_range(index[-1] + pd.Timedelta(days=1), periods=ahead))


def event_positions(times, cal, ex):
    """Row number of the first trading session whose close comes after each event."""
    t = pd.DatetimeIndex(times)
    if t.tz is None:
        t = t.tz_localize(US_TZ, ambiguous=np.zeros(len(t), bool), nonexistent="shift_forward")
    local = t.tz_convert(ex.tz)
    minutes = np.asarray(local.hour * 60 + local.minute)
    day = local.tz_localize(None).normalize() + pd.to_timedelta(
        (minutes >= ex.close_min).astype(int), unit="D")
    return np.asarray(cal.searchsorted(day, side="left"))


def align_series(s, n, cal, ex, avail_hour):
    """Put a daily US series on the stock's calendar, available from `avail_hour` ET."""
    s = s.dropna()
    if s.empty:
        return np.full(n, np.nan)
    t = pd.DatetimeIndex(s.index)
    t = (t.tz_localize(None) if t.tz is not None else t).normalize() + pd.Timedelta(hours=avail_hour)
    pos = event_positions(t, cal, ex)
    ok = pos < n
    daily = pd.Series(s.to_numpy()[ok]).groupby(pos[ok]).last()
    return daily.reindex(range(n)).ffill().to_numpy()


def since_until(pos_past, pos_future, n, cap_since, cap_until):
    i = np.arange(n)
    if len(pos_past):
        k = np.searchsorted(pos_past, i, side="right") - 1
        since = np.where(k >= 0, i - pos_past[np.clip(k, 0, None)], cap_since)
    else:
        k, since = np.full(n, -1), np.full(n, cap_since)
    if len(pos_future):
        j = np.searchsorted(pos_future, i, side="right")
        until = np.where(j < len(pos_future),
                         pos_future[np.clip(j, 0, len(pos_future) - 1)] - i, cap_until)
    else:
        until = np.full(n, cap_until)
    return np.minimum(since, cap_since), np.minimum(until, cap_until), k


# ---- Earnings --------------------------------------------------------------
def load_earnings(ticker):
    import yfinance as yf
    e = yf.Ticker(ticker).get_earnings_dates(limit=60)
    if e is None or e.empty:
        return None

    def col(key):
        for c in e.columns:
            if key in c.lower():
                return pd.to_numeric(e[c], errors="coerce")
        return pd.Series(np.nan, index=e.index)

    return pd.DataFrame({"surprise": col("surprise"), "reported": col("reported")},
                        index=e.index).sort_index()


def earnings_features(earn, close, cal, ex):
    n = len(close)
    pos = event_positions(earn.index, cal, ex)
    order = np.argsort(pos, kind="stable")
    pos, surprise = pos[order], earn["surprise"].to_numpy(float)[order]
    # Release dates are usually confirmed only a few weeks ahead, so cap "days until" at 15.
    since, until, k = since_until(pos, pos, n, 70, 15)
    has = k >= 0
    kk = np.clip(k, 0, None)
    ret = close.pct_change().fillna(0).to_numpy()
    last = np.where(has, pos[kk], 0).clip(0, n - 1)
    return pd.DataFrame({
        "earn_days_since": since,
        "earn_days_until": until,
        "earn_next_day": (until == 1).astype(int),
        "earn_last_surprise": np.where(has, np.nan_to_num(surprise[kk]), 0).clip(-100, 100),
        "earn_last_reaction": np.where(has, ret[last], 0),
    }, index=close.index)


# ---- Fed -------------------------------------------------------------------
def fomc_features(index, cal, ex):
    n = len(index)
    sched = pd.to_datetime(FOMC_SCHEDULED) + pd.Timedelta(hours=14)
    p_sched = np.sort(event_positions(sched, cal, ex))
    p_all = np.sort(np.concatenate([p_sched, event_positions(pd.to_datetime(FOMC_UNSCHEDULED), cal, ex)]))
    since, until, _ = since_until(p_all, p_sched, n, 60, 60)
    return pd.DataFrame({"fomc_days_since": since, "fomc_days_until": until,
                         "fomc_next_day": (until == 1).astype(int)}, index=index)


def http_get(url, timeout=30):
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0 stock-predictor"}),
                 timeout=timeout) as r:
        return r.read()


def load_fed_rate():
    """Upper bound of the Fed funds target range, daily (FRED series DFEDTARU)."""
    from io import BytesIO
    raw = pd.read_csv(BytesIO(http_get(
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFEDTARU")))
    s = pd.Series(pd.to_numeric(raw.iloc[:, 1], errors="coerce").to_numpy(),
                  index=pd.to_datetime(raw.iloc[:, 0])).dropna()
    return s


def fed_rate_features(rate, index, cal, ex):
    n = len(index)
    move = np.sign(rate.diff()).replace(0, np.nan).ffill().fillna(0)
    feats = {"fed_rate": rate, "fed_chg_3m": rate - rate.shift(91),
             "fed_chg_12m": rate - rate.shift(365), "fed_last_move": move}
    # A new target takes effect the day after the decision; available from 9:00 ET.
    return pd.DataFrame({k: align_series(v, n, cal, ex, 9) for k, v in feats.items()}, index=index)


def market_rate_features(index, cal, ex, years):
    """Treasury yields (market's view of the Fed) and VIX (market fear gauge)."""
    import yfinance as yf
    m = yf.download(["^IRX", "^TNX", "^VIX"], period=f"{years + 1}y", interval="1d",
                    auto_adjust=False, progress=False)
    c = m["Close"] if isinstance(m.columns, pd.MultiIndex) else m
    irx, tnx, vix = (c[t].dropna() for t in ("^IRX", "^TNX", "^VIX"))
    if min(len(irx), len(tnx), len(vix)) < 30:
        raise RuntimeError("not enough yield/VIX data returned")
    feats = {"t3m_chg_5d": irx.diff(5), "t10y_chg_5d": tnx.diff(5), "t10y_chg_20d": tnx.diff(20),
             "curve_10y_3m": (tnx - irx).dropna(), "vix": vix, "vix_chg_5d": vix.pct_change(5)}
    # VIX settles at 4:15 pm ET, so these count from the next US session.
    n = len(index)
    return pd.DataFrame({k: align_series(v, n, cal, ex, 16.25) for k, v in feats.items()}, index=index)


# ---- News ------------------------------------------------------------------
def fetch_news(ticker, key, months, cache_dir="."):
    """Daily-dated headlines with ticker sentiment from Alpha Vantage, cached on disk.

    The free key allows 25 requests a day; one request covers one calendar month.
    Finished months are cached, so a longer history builds up over several runs.
    """
    safe = ticker.replace("^", "").replace(".", "_")
    cache, meta = Path(cache_dir, f"news_cache_{safe}.csv"), Path(cache_dir, f"news_cache_{safe}.json")
    news = pd.read_csv(cache, dtype={"time": str}) if cache.exists() else pd.DataFrame()
    done = set(json.loads(meta.read_text())) if meta.exists() else set()

    current = pd.Timestamp.now(tz=US_TZ).tz_localize(None).to_period("M")
    periods = pd.period_range(end=current, periods=months, freq="M")[::-1]   # newest first
    todo = [p for p in periods if str(p) not in done or p == current]
    new_rows, fetched, truncated = [], [], []
    for p in todo:
        q = urlencode({"function": "NEWS_SENTIMENT", "tickers": ticker, "sort": "RELEVANCE",
                       "limit": 1000, "apikey": key,
                       "time_from": p.start_time.strftime("%Y%m%dT0000"),
                       "time_to": p.end_time.strftime("%Y%m%dT2359")})
        try:
            js = json.loads(http_get(f"https://www.alphavantage.co/query?{q}"))
        except Exception as e:
            print(f"  News request failed ({e}); continuing with cached news.")
            break
        if "feed" not in js:
            msg = js.get("Information") or js.get("Note") or js.get("Error Message") or str(js)[:200]
            print(f"  Alpha Vantage stopped at {p}: {msg}")
            break
        for a in js["feed"]:
            ts = next((t for t in a.get("ticker_sentiment", [])
                       if t.get("ticker", "").upper() == ticker.upper()), None)
            if ts:
                new_rows.append({"time": a["time_published"], "title": a.get("title", ""),
                                 "source": a.get("source", ""), "period": str(p),
                                 "sentiment": float(ts["ticker_sentiment_score"]),
                                 "relevance": float(ts["relevance_score"])})
        if len(js["feed"]) >= 1000:
            truncated.append(str(p))
        fetched.append(str(p))
        time.sleep(1.2)

    if fetched:
        if not news.empty:
            news = news[~news["period"].isin(fetched)]
        news = pd.concat([news, pd.DataFrame(new_rows)], ignore_index=True)
        news = news.drop_duplicates(["time", "title"]).sort_values("time")
        news.to_csv(cache, index=False)
        done |= {f for f in fetched if f != str(current)}
        meta.write_text(json.dumps(sorted(done)))
    if truncated:
        print(f"  Note: {len(truncated)} month(s) hit the 1000-article cap; "
              "the most relevant 1000 were kept.")
    covered = done | ({str(current)} if str(current) in fetched or str(current) in done else set())
    if not news.empty:
        covered |= set(news["period"].astype(str))   # include partial current-month data
    return news, covered


def news_features(news, covered, index, cal, ex):
    n = len(index)
    if news.empty:
        return None
    # Timestamps are read as US Eastern. If they are really UTC this errs on the
    # safe side (articles are dated later, never earlier, than they appeared).
    t = pd.to_datetime(news["time"].astype(str), format="%Y%m%dT%H%M%S", errors="coerce")
    ok = t.notna().to_numpy()
    pos = event_positions(t[ok], cal, ex)
    d = pd.DataFrame({"pos": pos, "s": news["sentiment"].to_numpy()[ok],
                      "w": news["relevance"].to_numpy()[ok].clip(0.01, None)})
    d = d[d["pos"] < n]
    d["sw"] = d["s"] * d["w"]
    g = d.groupby("pos")
    cnt = g.size().reindex(range(n)).fillna(0).to_numpy()
    sw = g["sw"].sum().reindex(range(n)).fillna(0)
    w = g["w"].sum().reindex(range(n)).fillna(0)
    sent = (sw / w.replace(0, np.nan)).fillna(0).to_numpy()
    sent_5d = (sw.rolling(5, min_periods=1).sum() /
               w.rolling(5, min_periods=1).sum().replace(0, np.nan)).fillna(0).to_numpy()
    cnt_s = pd.Series(cnt)
    covered_rows = np.isin(index.to_period("M").astype(str), list(covered)).astype(int)
    return pd.DataFrame({
        "news_sentiment": sent,
        "news_sentiment_5d": sent_5d,
        "news_sentiment_vs_20d": sent_5d - pd.Series(sent_5d).rolling(20, min_periods=1).mean().to_numpy(),
        "news_count_log": np.log1p(cnt),
        "news_count_vs_20d": (cnt_s / cnt_s.rolling(20, min_periods=1).mean().replace(0, np.nan)).fillna(0).to_numpy(),
        "news_covered": covered_rows,
    }, index=index)


# ---- Assemble ----------------------------------------------------------------
def build_event_features(ticker, df, ex, years, news_key, news_months):
    cal, n, parts, ctx = trading_calendar(df.index), len(df), [], {}

    def attempt(label, fn):
        try:
            out = fn()
            if out is not None:
                parts.append(out)
                print(f"  ✓ {label}: {out.shape[1]} features")
            else:
                print(f"  – {label}: no data")
            return out
        except Exception as e:
            print(f"  ✗ {label}: unavailable ({type(e).__name__}: {str(e)[:80]})")

    print("Loading event data…")
    earn = [None]

    def _earn():
        earn[0] = load_earnings(ticker)
        return None if earn[0] is None else earnings_features(earn[0], df["Close"], cal, ex)
    attempt("Earnings (Yahoo Finance)", _earn)
    attempt("FOMC meeting calendar", lambda: fomc_features(df.index, cal, ex))
    rate = [None]

    def _fed():
        rate[0] = load_fed_rate()
        return fed_rate_features(rate[0], df.index, cal, ex)
    attempt("Fed funds target rate (FRED)", _fed)
    attempt("Treasury yields & VIX", lambda: market_rate_features(df.index, cal, ex, years))

    news, covered, news_df = pd.DataFrame(), set(), None
    if news_key:
        def _news():
            nonlocal news, covered, news_df
            news, covered = fetch_news(ticker, news_key, news_months)
            news_df = news_features(news, covered, df.index, cal, ex)
            return news_df
        attempt("News sentiment (Alpha Vantage)", _news)
    else:
        print("  – News sentiment: skipped (add --news-key, free at alphavantage.co)")

    # Context for the report
    today = pd.Timestamp.now(tz=US_TZ)
    if earn[0] is not None:
        e = earn[0]
        future = e.index[e.index > today]
        ctx["next_earnings"] = future.min() if len(future) else None
        past = e[e.index <= today].dropna(subset=["surprise"])
        ctx["last_surprise"] = (past.index[-1], past["surprise"].iloc[-1]) if len(past) else None
    upcoming = [d for d in pd.to_datetime(FOMC_SCHEDULED) if d.date() >= today.date()]
    ctx["next_fomc"] = upcoming[0] if upcoming else None
    if not upcoming or upcoming[-1] < today.tz_localize(None) + pd.Timedelta(days=60):
        print("  Note: the FOMC date list is running out. Add newly confirmed dates to FOMC_SCHEDULED.")
    if rate[0] is not None:
        ctx["fed_rate"] = (rate[0].index[-1], rate[0].iloc[-1])
    if not news.empty:
        ctx["headlines"] = news.sort_values("time").tail(5)
        ctx["news_days"] = int(news_df["news_covered"].sum()) if news_df is not None else 0

    extras = pd.concat(parts, axis=1) if parts else None
    return extras, ctx


def build_dataset(df, extras=None):
    X = build_features(df)
    if extras is not None:
        X = X.join(extras)
    next_ret = df["Close"].pct_change().shift(-1)
    y = (next_ret > 0).astype(int)
    data = X.assign(target=y, next_ret=next_ret).dropna()
    latest_X = X.dropna().iloc[[-1]]
    return data[X.columns], data["target"], data["next_ret"], latest_X


# --------------------------------------------------------------------------
# 4. Models and walk-forward backtest
# --------------------------------------------------------------------------
def make_model(name):
    if name == "gb":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_depth=3,
                                              l2_regularization=1.0, random_state=42)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20,
                                      n_jobs=-1, random_state=42)
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    raise ValueError(name)


def walk_forward(X, y, model_name, min_train=TRADING_DAYS * 2, step=21):
    """Retrain every `step` days on all data before that point (no look-ahead)."""
    probs = pd.Series(np.nan, index=X.index)
    with threadpool_limits(1):       # small data: one thread avoids slow thread contention
        for start in range(min_train, len(X), step):
            end = min(start + step, len(X))
            model = make_model(model_name).fit(X.iloc[:start], y.iloc[:start])
            probs.iloc[start:end] = model.predict_proba(X.iloc[start:end])[:, 1]
    return probs.dropna()


def evaluate(probs, y, next_ret, threshold, cost_bps):
    y_t, r = y.loc[probs.index], next_ret.loc[probs.index]
    pred = (probs > 0.5).astype(int)
    position = (probs > threshold).astype(int)
    trades = position.diff().abs().fillna(position.iloc[0])
    strat = position * r - trades * cost_bps / 10_000
    equity = pd.DataFrame({"Model strategy": (1 + strat).cumprod(), "Buy & hold": (1 + r).cumprod()})

    def stats(rets):
        total = (1 + rets).prod() - 1
        years = len(rets) / TRADING_DAYS
        cagr = (1 + total) ** (1 / years) - 1 if years > 0 else np.nan
        sharpe = rets.mean() / rets.std() * np.sqrt(TRADING_DAYS) if rets.std() > 0 else 0
        curve = (1 + rets).cumprod()
        return total, cagr, sharpe, (curve / curve.cummax() - 1).min()

    return {
        "n_days": len(y_t),
        "accuracy": accuracy_score(y_t, pred),
        "precision_up": precision_score(y_t, pred, zero_division=0),
        "auc": roc_auc_score(y_t, probs) if y_t.nunique() > 1 else np.nan,
        "baseline_always_up": y_t.mean(),
        "baseline_yesterday": accuracy_score(y_t.iloc[1:], y_t.shift(1).iloc[1:].astype(int)),
        "time_in_market": position.mean(),
        "n_trades": int(trades.sum()),
        "strategy": stats(strat),
        "buy_hold": stats(r),
    }, equity


# --------------------------------------------------------------------------
# 5. Report
# --------------------------------------------------------------------------
def print_report(name, res, model_name, threshold, cost_bps, n_features):
    line = "=" * 64
    print(f"\n{line}\n  WALK-FORWARD BACKTEST — {name}  (model: {model_name}, "
          f"{n_features} features)\n{line}")
    print(f"  Out-of-sample days tested : {res['n_days']}")
    print(f"  Model accuracy            : {res['accuracy']:.1%}")
    print(f"  Precision when saying UP  : {res['precision_up']:.1%}")
    print(f"  ROC AUC (0.50 = random)   : {res['auc']:.3f}")
    print(f"  Baseline 'always UP'      : {res['baseline_always_up']:.1%}")
    print(f"  Baseline 'same as today'  : {res['baseline_yesterday']:.1%}")
    edge = res["accuracy"] - max(res["baseline_always_up"], res["baseline_yesterday"])
    print(f"  Edge over best baseline   : {edge:+.1%}")
    print(f"\n  Trading rule: hold the stock when P(up) > {threshold:.2f}, cost {cost_bps} bps/trade")
    print(f"  Time in market: {res['time_in_market']:.0%}   Trades: {res['n_trades']}")
    print(f"  {'':18}{'Total':>10}{'CAGR':>9}{'Sharpe':>8}{'Max DD':>9}")
    for label, key in (("Model strategy", "strategy"), ("Buy & hold", "buy_hold")):
        t, c, s, m = res[key]
        print(f"  {label:18}{t:>10.1%}{c:>9.1%}{s:>8.2f}{m:>9.1%}")


def print_context(ctx):
    if not ctx:
        return
    print(f"\n  Event context")
    if ctx.get("next_earnings") is not None:
        print(f"    Next earnings     : {ctx['next_earnings']:%Y-%m-%d %H:%M} ET")
    if ctx.get("last_surprise"):
        d, s = ctx["last_surprise"]
        print(f"    Last EPS surprise : {s:+.1f}% ({d:%Y-%m-%d})")
    if ctx.get("next_fomc") is not None:
        print(f"    Next Fed decision : {ctx['next_fomc']:%Y-%m-%d} 14:00 ET")
    if ctx.get("fed_rate"):
        d, r = ctx["fed_rate"]
        print(f"    Fed funds target  : {r - 0.25:.2f}–{r:.2f}% (as of {d:%Y-%m-%d})")
    if ctx.get("headlines") is not None:
        print(f"    News coverage     : {ctx.get('news_days', 0)} trading days with news data")
        print("    Latest headlines (sentiment −1 bearish … +1 bullish):")
        for _, h in ctx["headlines"].iloc[::-1].iterrows():
            t = pd.to_datetime(str(h["time"]), format="%Y%m%dT%H%M%S")
            print(f"      {t:%m-%d %H:%M} {h['sentiment']:+.2f}  {str(h['title'])[:70]}")


def feature_importance(model, X, y):
    from sklearn.inspection import permutation_importance
    tail = slice(-TRADING_DAYS, None)
    imp = permutation_importance(model, X.iloc[tail], y.iloc[tail], n_repeats=5,
                                 random_state=0, scoring="roc_auc")
    return pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)


def save_chart(equity, probs, name, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(equity.index, equity["Model strategy"], label="Model strategy", color="#2563eb", lw=1.6)
    ax1.plot(equity.index, equity["Buy & hold"], label="Buy & hold", color="#9ca3af", lw=1.4)
    ax1.set_title(f"{name}: out-of-sample growth of 1 unit invested")
    ax1.legend(frameon=False)
    ax2.plot(probs.index, probs.rolling(10).mean(), color="#16a34a", lw=1.2)
    ax2.axhline(0.5, color="#6b7280", ls="--", lw=0.8)
    ax2.set_ylabel("P(up), 10-day avg")
    for a in (ax1, ax2):
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="ML next-day stock direction predictor")
    p.add_argument("ticker", nargs="?", help="e.g. AAPL, NVDA, QQQ, 005930.KS")
    p.add_argument("--csv", help="load prices from CSV instead of Yahoo")
    p.add_argument("--demo", action="store_true", help="synthetic data, no internet")
    p.add_argument("--years", type=int, default=10, help="years of history (default 10)")
    p.add_argument("--model", choices=["gb", "rf", "lr"], default="gb",
                   help="gb=gradient boosting, rf=random forest, lr=logistic regression")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="probability needed to hold the stock in the backtest")
    p.add_argument("--cost", type=float, default=5, help="trading cost in basis points")
    p.add_argument("--news-key", default=os.environ.get("ALPHAVANTAGE_API_KEY"),
                   help="Alpha Vantage API key for news sentiment")
    p.add_argument("--news-months", type=int, default=24,
                   help="months of news history to collect (cached; free key = 25 months/day)")
    p.add_argument("--no-events", action="store_true", help="price features only")
    p.add_argument("--compare", action="store_true",
                   help="also backtest without event features and compare")
    p.add_argument("--chart", default="backtest.png", help="output chart file")
    a = p.parse_args()

    ex = exchange_for(a.ticker) if a.ticker else exchange_for("")
    if a.demo:
        df, name = make_demo_data(), "DEMO (synthetic)"
    elif a.csv:
        df, name = load_csv(a.csv), (a.ticker or a.csv).upper()
    elif a.ticker:
        df, name = load_yahoo(a.ticker, a.years, ex), a.ticker.upper()
    else:
        p.error("give a ticker, --csv FILE, or --demo")
    print(f"Loaded {len(df)} days for {name}: {df.index[0].date()} → {df.index[-1].date()}")

    extras, ctx = None, {}
    if a.ticker and not a.demo and not a.no_events:
        extras, ctx = build_event_features(a.ticker, df, ex, a.years, a.news_key, a.news_months)

    X, y, next_ret, latest_X = build_dataset(df, extras)
    if len(X) < TRADING_DAYS * 3:
        sys.exit("Need at least ~3 years of data after feature warm-up. Try --years 10.")

    print("Running walk-forward backtest (retraining monthly)…")
    probs = walk_forward(X, y, a.model)
    res, equity = evaluate(probs, y, next_ret, a.threshold, a.cost)
    print_report(name, res, a.model, a.threshold, a.cost, X.shape[1])

    if a.compare and extras is not None:
        base_cols = build_features(df).columns
        base_probs = walk_forward(X[base_cols], y, a.model)
        base_res, _ = evaluate(base_probs, y, next_ret, a.threshold, a.cost)
        print(f"\n  With vs. without event features (same test days)")
        print(f"  {'':22}{'Accuracy':>10}{'AUC':>8}{'Sharpe':>8}")
        for label, r in (("Price features only", base_res), ("Price + events", res)):
            print(f"  {label:22}{r['accuracy']:>10.1%}{r['auc']:>8.3f}{r['strategy'][2]:>8.2f}")

    model = make_model(a.model).fit(X, y)
    p_up = model.predict_proba(latest_X)[0, 1]
    imp = feature_importance(model, X, y)
    print("\n  Most influential features (in-sample, last year):")
    for feat, val in imp.head(8).items():
        print(f"    {feat:22} {val:+.4f}")

    print_context(ctx)
    last_date, last_close = df.index[-1].date(), df["Close"].iloc[-1]
    confidence = abs(p_up - 0.5) * 2
    print(f"\n{'=' * 64}\n  PREDICTION FOR NEXT TRADING DAY AFTER {last_date}\n{'=' * 64}")
    print(f"  Last close        : {last_close:,.2f}")
    print(f"  Probability of UP : {p_up:.1%}")
    print(f"  Direction         : {'UP ▲' if p_up > 0.5 else 'DOWN ▼'}   (confidence {confidence:.0%}; "
          f"{'weak' if confidence < 0.1 else 'moderate' if confidence < 0.25 else 'strong'})")
    if "earn_next_day" in latest_X and latest_X["earn_next_day"].iloc[0]:
        print("  ⚠  Earnings reaction expected next session: moves are larger and less predictable.")
    if "fomc_next_day" in latest_X and latest_X["fomc_next_day"].iloc[0]:
        print("  ⚠  Fed decision next session: expect higher volatility.")
    if res["auc"] < 0.53:
        print("  ⚠  Backtest AUC is near 0.50: on this stock the model has shown")
        print("     little real predictive power. Treat this signal as noise.")
    print("\n  Not financial advice. Past performance does not predict future results.")
    save_chart(equity, probs, name, a.chart)
    print(f"  Chart saved to {a.chart}")


if __name__ == "__main__":
    main()
