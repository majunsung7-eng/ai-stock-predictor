#!/usr/bin/env python3
"""
AI 주가 예측기 — 1·3·6개월 뒤 가격 예측 (머신러닝)
=====================================================
몇 달 뒤 주가의 '예상 가격(중앙값)'과 '가격이 들어갈 범위(50%·80%)',
'오를 확률'을 계산하고, 같은 방법이 과거에 실제로 얼마나 맞았는지를
숫자로 검증해서 함께 보여줍니다.

사용하는 정보
  • 가격·차트     단기/장기 모멘텀, 52주 고가·저가 대비 위치, 변동성, RSI, MACD 등
  • 시장 대비     지수(S&P 500 또는 KOSPI) 대비 상대 강도, 베타
  • 금리·시장     연준 기준금리, 미국 국채 금리, VIX
  • 실적          어닝 서프라이즈, 실적 발표 후 경과일 (Yahoo Finance)
  • 재무 (선택)   PER, 매출·순이익·EPS 성장률, 영업·순이익률과 그 변화
                 (Alpha Vantage 무료 키 필요, 미국 주식)

정확도를 부풀리지 않기 위한 장치
  • 시간 순서대로 학습 → 그 뒤 기간 예측을 한 달씩 옮겨가며 반복 (walk-forward)
  • 예측 기간이 겹치는 데이터는 학습에서 제외 (purge) — 미래 정보 유출 방지
  • 재무 정보는 실제 실적 발표일 이후에만 사용, 주식 분할도 자동 보정
  • 가격 범위는 과거 예측 오차로 보정 (80% 범위가 실제로 약 80% 맞는지 확인)
  • '변화 없음'·'평균 추세' 같은 단순 예측과 비교

사용법
  pip install yfinance scikit-learn pandas numpy matplotlib
  python stock_forecaster.py AAPL
  python stock_forecaster.py NVDA --fund-key 내_ALPHA_VANTAGE_키
  python stock_forecaster.py 005930.KS --horizons 1,3,6,12
  python stock_forecaster.py --demo

  stock_predictor.py 파일이 같은 폴더에 있어야 합니다.
  무료 키: https://www.alphavantage.co/support/#api-key
  (또는 환경 변수 ALPHAVANTAGE_API_KEY)

주의: 교육·연구용입니다. 투자 조언이 아니며, 몇 달 뒤 주가는 누구도 정확히
예측할 수 없습니다. 이 프로그램은 그 불확실성을 숫자로 보여주는 도구입니다.
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

try:
    from stock_predictor import (TRADING_DAYS, US_TZ, align_series, build_features,
                                 earnings_features, event_positions, exchange_for,
                                 fed_rate_features, http_get, load_csv, load_earnings,
                                 load_fed_rate, load_yahoo, make_demo_data,
                                 market_rate_features, trading_calendar)
except ImportError:
    sys.exit("stock_predictor.py 파일을 이 파일과 같은 폴더에 두세요.")

warnings.filterwarnings("ignore")

MONTH = 21                      # 거래일 기준 한 달
MIN_TRAIN = TRADING_DAYS * 3    # 최소 학습 기간 3년
BENCHMARK = {"KS": "^KS11", "KQ": "^KQ11", "T": "^N225", "HK": "^HSI"}


# --------------------------------------------------------------------------
# 1. 장기 가격 특징 + 시장 대비 특징
# --------------------------------------------------------------------------
def long_features(df):
    c = df["Close"]
    r = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    for n in (63, 126, 252):
        f[f"mom_{n}"] = c.pct_change(n)
    f["mom_12_1"] = c.shift(21) / c.shift(252) - 1          # 최근 1개월 제외 12개월 모멘텀
    f["dist_52w_high"] = c / c.rolling(252).max() - 1
    f["dist_52w_low"] = c / c.rolling(252).min() - 1
    f["vol_63"] = r.rolling(63).std()
    f["vol_252"] = r.rolling(252).std()
    f["vol_ratio"] = r.rolling(20).std() / f["vol_63"]
    f["trend_r2_126"] = r.rolling(126).mean() / r.rolling(126).std()   # 추세의 꾸준함
    return f


def load_close(ticker, years):
    import yfinance as yf
    d = yf.download(ticker, period=f"{years}y", interval="1d", auto_adjust=True, progress=False)
    if d is None or d.empty:
        raise RuntimeError(f"{ticker} 데이터 없음")
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    s = d["Close"].dropna()
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep="last")]


def benchmark_features(df, bench):
    """같은 거래소 지수 대비 상대 강도와 베타 (지수는 같은 시간에 마감)."""
    b = bench.reindex(df.index).ffill()
    c = df["Close"]
    rs, rb = np.log(c).diff(), np.log(b).diff()
    f = pd.DataFrame(index=df.index)
    for n in (21, 63, 126, 252):
        f[f"rel_mom_{n}"] = c.pct_change(n) - b.pct_change(n)
    f["bench_mom_63"] = b.pct_change(63)
    f["bench_dist_high"] = b / b.rolling(252).max() - 1
    f["beta_252"] = rs.rolling(252).cov(rb) / rb.rolling(252).var()
    return f


# --------------------------------------------------------------------------
# 2. 재무 정보 (Alpha Vantage: EARNINGS + INCOME_STATEMENT)
# --------------------------------------------------------------------------
def av_get(function, symbol, key, max_age_days=7):
    cache = Path(f"fund_{function}_{symbol.replace('.', '_')}.json")
    if cache.exists() and time.time() - cache.stat().st_mtime < max_age_days * 86400:
        return json.loads(cache.read_text())
    from urllib.parse import urlencode
    js = json.loads(http_get("https://www.alphavantage.co/query?" +
                             urlencode({"function": function, "symbol": symbol, "apikey": key})))
    if "Information" in js or "Note" in js or "Error Message" in js or not js:
        raise RuntimeError((js.get("Information") or js.get("Note") or
                            js.get("Error Message") or "빈 응답")[:120])
    cache.write_text(json.dumps(js))
    return js


def load_splits(ticker):
    try:
        import yfinance as yf
        s = yf.Ticker(ticker).splits
        if s is None or len(s) == 0:
            return pd.Series(dtype=float)
        s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
        return s[s > 0]
    except Exception:
        return pd.Series(dtype=float)


def fix_split_basis(q, splits):
    """EPS가 분할 전 기준(raw)인지 자동 판별해서 현재 주가 기준으로 맞춤.

    '순이익 ÷ EPS = 주식 수'가 분할 시점에 갑자기 몇 배로 뛰면 raw 기준이라는 뜻.
    """
    if splits.empty or q["eps"].notna().sum() < 8 or q["net_income"].notna().sum() < 8:
        return q, "확인 불필요"
    factor = np.array([splits[splits.index > d].prod() for d in q["avail"].dt.tz_localize(None)])
    if (factor == 1).all():
        return q, "확인 불필요"
    implied = (q["net_income"] / q["eps"]).to_numpy()
    ok = np.isfinite(implied) & (implied > 0)
    if ok.sum() < 8:
        return q, "판별 불가"
    jump_raw = np.abs(np.diff(np.log(implied[ok]))).sum()
    jump_adj = np.abs(np.diff(np.log(implied[ok] * factor[ok]))).sum()
    if jump_adj < jump_raw:
        q = q.copy()
        q["eps"] = q["eps"] / factor
        return q, "분할 전 EPS → 분할 보정 적용"
    return q, "이미 분할 반영됨"


def load_fundamentals(ticker, key):
    e = av_get("EARNINGS", ticker, key).get("quarterlyEarnings", [])
    i = av_get("INCOME_STATEMENT", ticker, key).get("quarterlyReports", [])
    if not e:
        raise RuntimeError("분기 실적 데이터 없음")
    E = pd.DataFrame(e)
    I = pd.DataFrame(i) if i else pd.DataFrame(columns=["fiscalDateEnding"])
    for c in ("totalRevenue", "operatingIncome", "netIncome"):
        if c not in I:
            I[c] = np.nan
    q = E.merge(I[["fiscalDateEnding", "totalRevenue", "operatingIncome", "netIncome"]],
                on="fiscalDateEnding", how="left")
    num = lambda s: pd.to_numeric(s.replace("None", np.nan), errors="coerce")
    q = pd.DataFrame({
        "fiscal": pd.to_datetime(q["fiscalDateEnding"]),
        "reported": pd.to_datetime(q.get("reportedDate"), errors="coerce"),
        "report_time": q.get("reportTime", pd.Series("", index=q.index)).fillna("").astype(str),
        "eps": num(q["reportedEPS"]),
        "surprise_pct": num(q.get("surprisePercentage", pd.Series(np.nan, index=q.index))),
        "revenue": num(q["totalRevenue"]), "op_income": num(q["operatingIncome"]),
        "net_income": num(q["netIncome"]),
    }).sort_values("fiscal").drop_duplicates("fiscal").reset_index(drop=True)
    # 공개 시점: 장 전 발표면 그날 08:00, 아니면(장 후·미상) 16:30 ET로 보수적으로 처리.
    # 발표일이 없으면 분기 말 + 60일.
    day = q["reported"].fillna(q["fiscal"] + pd.Timedelta(days=60))
    hour = np.where(q["report_time"].str.startswith("pre"), 8.0, 16.5)
    q["avail"] = (day + pd.to_timedelta(hour, unit="h")).dt.tz_localize(US_TZ)
    q = q[q["avail"] <= pd.Timestamp.now(tz=US_TZ)].reset_index(drop=True)
    return q


def fundamental_features(q, close, cal, ex):
    n = len(close)
    t = pd.DataFrame(index=q.index)
    t["ttm_eps"] = q["eps"].rolling(4).sum()
    rev, op, ni = (q[c].rolling(4).sum() for c in ("revenue", "op_income", "net_income"))
    growth = lambda s: (s - s.shift(4)) / s.shift(4).abs()
    t["eps_growth"] = growth(t["ttm_eps"]).clip(-3, 3)
    t["rev_growth"] = growth(rev).clip(-1, 3)
    t["rev_growth_q"] = growth(q["revenue"]).clip(-1, 3)
    t["ni_growth"] = growth(ni).clip(-3, 3)
    t["op_margin"] = op / rev
    t["net_margin"] = ni / rev
    t["op_margin_chg"] = t["op_margin"] - t["op_margin"].shift(4)
    t["fund_surprise"] = q["surprise_pct"].clip(-100, 100)

    pos = event_positions(q["avail"], cal, ex)
    ok = pos < n
    daily = t[ok].groupby(pos[ok]).last().reindex(range(n)).ffill()
    daily.index = close.index
    last_pos = pd.Series(np.where(ok, pos, np.nan)).dropna().astype(int)
    rep = pd.Series(np.nan, index=range(n))
    rep.iloc[last_pos.to_numpy()] = last_pos.to_numpy()
    rep = rep.ffill()
    daily["days_since_report"] = (np.arange(n) - rep.to_numpy()).clip(0, 130)

    eps = daily.pop("ttm_eps")
    daily["earnings_yield"] = (eps / close).clip(-0.5, 0.5)
    log_pe = np.log((close / eps).where(eps > 0)).clip(0, np.log(500))
    daily["log_pe"] = log_pe
    daily["pe_vs_3y"] = log_pe - log_pe.rolling(756, min_periods=252).median()
    return daily, (close.iloc[-1] / eps.iloc[-1] if eps.iloc[-1] > 0 else np.nan)


# --------------------------------------------------------------------------
# 3. 데이터 조립
# --------------------------------------------------------------------------
def build_all(ticker, df, ex, years, fund_key, use_events):
    core = pd.concat([build_features(df).drop(columns="day_of_week"), long_features(df)], axis=1)
    extras, ctx = [], {}
    if not (ticker and use_events):
        return core, core.columns, ctx

    cal, n = trading_calendar(df.index), len(df)

    def attempt(label, fn):
        try:
            out = fn()
            if out is None:
                print(f"  – {label}: 데이터 없음")
            else:
                extras.append(out)
                print(f"  ✓ {label}: {out.shape[1]}개")
        except Exception as e:
            print(f"  ✗ {label}: 사용 불가 ({type(e).__name__}: {str(e)[:70]})")

    print("추가 데이터 불러오는 중…")
    suffix = ticker.rsplit(".", 1)[-1].upper() if "." in ticker else ""
    bench = BENCHMARK.get(suffix, "^GSPC")
    attempt(f"시장 지수 대비 ({bench})", lambda: benchmark_features(df, load_close(bench, years + 1)))
    attempt("국채 금리·VIX", lambda: market_rate_features(df.index, cal, ex, years))

    def _fed():
        rate = load_fed_rate()
        ctx["fed_rate"] = rate.iloc[-1]
        return fed_rate_features(rate, df.index, cal, ex)
    attempt("연준 기준금리 (FRED)", _fed)

    def _earn():
        e = load_earnings(ticker)
        if e is None:
            return None
        f = earnings_features(e, df["Close"], cal, ex)
        return f[["earn_days_since", "earn_last_surprise", "earn_last_reaction"]]
    attempt("실적 발표 (Yahoo)", _earn)

    if fund_key and ex.is_us:
        def _fund():
            q = load_fundamentals(ticker, fund_key)
            q, note = fix_split_basis(q, load_splits(ticker))
            print(f"    주식 분할 점검: {note}")
            f, pe = fundamental_features(q, df["Close"], cal, ex)
            ctx["pe"], ctx["n_quarters"] = pe, len(q)
            ctx["last_report"] = q["reported"].iloc[-1]
            return f
        attempt("재무 (PER·성장률·이익률, Alpha Vantage)", _fund)
    elif fund_key:
        print("  – 재무: Alpha Vantage는 미국 주식만 지원해서 건너뜀")
    else:
        print("  – 재무 (PER 등): 건너뜀 (--fund-key 로 추가, alphavantage.co 무료 키)")

    X = pd.concat([core] + extras, axis=1)
    return X, core.columns, ctx


# --------------------------------------------------------------------------
# 4. 모델 · 검증
# --------------------------------------------------------------------------
def make_model():
    # 겹치는 기간 데이터라 실제 독립 표본이 적음 → 강하게 규제한 얕은 트리
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=250, learning_rate=0.03,
                                         max_depth=3, min_samples_leaf=60,
                                         l2_regularization=1.0, random_state=42)


W_GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0])


def blend(raw, drift, a, w):
    """기준선(a=0: 변화없음, a=1: 과거추세) + w × (ML 예측 − 기준선)."""
    base = a * drift
    return base + w * (raw - base)


def choose_weight(y, raw, drift):
    """기준선과 ML 반영 비중을 과거(정답이 확정된) 검증 오차로만 고름."""
    ok = np.isfinite(raw) & np.isfinite(y)
    if ok.sum() < 60:
        return 1.0, 0.0
    combos = [(a, w) for a in (0.0, 1.0) for w in W_GRID]
    mae = [np.mean(np.abs(y[ok] - blend(raw[ok], drift[ok], a, w))) for a, w in combos]
    return combos[int(np.argmin(mae))]


def walk_forward(X, target, scale, h, step=MONTH):
    """시간 순서대로 반복 검증. 학습에는 목표 기간이 테스트 시작 전에 끝난 행만 사용(purge).

    최종 예측 = 평균추세 + w × (ML 예측 − 평균추세). w는 그 시점까지 확정된
    과거 검증 성적으로만 고르므로, 미래를 보고 비중을 정하는 일이 없습니다.
    """
    n_known = int(target.notna().sum())          # 마지막 h일은 정답이 아직 없음
    N = len(X)
    raw, drift, pred = (np.full(N, np.nan) for _ in range(3))
    lo80, hi80, z_hist = (np.full(N, np.nan) for _ in range(3))
    yv, sv = target.to_numpy(), scale.to_numpy()

    with threadpool_limits(1):
        for s in range(MIN_TRAIN, n_known, step):
            e = min(s + step, n_known)
            cut = s - h                          # purge: 이 행 이전만 정답이 확정됨
            m = make_model().fit(X.iloc[:cut], yv[:cut])
            raw[s:e] = m.predict(X.iloc[s:e])
            drift[s:e] = np.median(yv[:cut])
            a, w = choose_weight(yv[:cut], raw[:cut], drift[:cut])
            pred[s:e] = blend(raw[s:e], drift[s:e], a, w)
            z_past = z_hist[:cut][np.isfinite(z_hist[:cut])]
            if len(z_past) >= 60:
                q10, q90 = np.quantile(z_past, [0.1, 0.9])
                lo80[s:e] = pred[s:e] + q10 * sv[s:e]
                hi80[s:e] = pred[s:e] + q90 * sv[s:e]
            z_hist[s:e] = (yv[s:e] - pred[s:e]) / sv[s:e]
    w_final = choose_weight(yv, raw, drift)
    return pred, drift, lo80, hi80, z_hist, w_final


def evaluate(target, pred, drift, lo80, hi80, h):
    m = np.isfinite(pred)
    y, p, d = target.to_numpy()[m], pred[m], drift[m]
    err = lambda q: np.mean(np.abs(np.exp(q - y) - 1))        # 가격 기준 평균 오차율
    c = np.isfinite(lo80[m])
    res = {
        "n": int(m.sum()), "indep": int(m.sum() / h),
        "mape_model": err(p), "mape_naive": err(np.zeros_like(y)), "mape_drift": err(d),
        # 예측 변화 0(변화없음)은 '상승'으로 간주
        "dir_model": np.mean((p >= 0) == (y > 0)), "always_up": np.mean(y > 0),
        "coverage80": np.mean((y[c] >= lo80[m][c]) & (y[c] <= hi80[m][c])) if c.any() else np.nan,
        "width80": np.mean(np.exp(hi80[m][c]) - np.exp(lo80[m][c])) if c.any() else np.nan,
    }
    res["skill"] = 1 - res["mape_model"] / min(res["mape_naive"], res["mape_drift"])
    return res


def forecast_now(X, target, scale, z_hist, h, aw):
    known = target.notna().to_numpy()
    with threadpool_limits(1):
        m = make_model().fit(X[known], target[known])
    p = blend(m.predict(X.iloc[[-1]])[0], float(target[known].median()), *aw)
    z = z_hist[np.isfinite(z_hist)]
    s = scale.iloc[-1]
    qs = np.quantile(z, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {"pred": p, "q": p + qs * s, "p_up": np.mean(p + z * s > 0)}


# --------------------------------------------------------------------------
# 5. 출력
# --------------------------------------------------------------------------
def won(x):
    return f"{x:,.0f}" if x >= 1000 else f"{x:,.2f}"


def verdict(r):
    price_gain = r["skill"] > 0.02
    dir_edge = r["dir_model"] - max(r["always_up"], 1 - r["always_up"])
    if price_gain and dir_edge > 0.03:
        v = "가격 오차·방향 모두 단순 예측보다 나음 → 약간의 예측력"
    elif dir_edge > 0.03:
        v = (f"방향은 '항상 상승'보다 {dir_edge:.0%}p 더 맞혔지만, 가격 오차는 단순 예측과 "
             "비슷 → 방향·범위 참고용")
    elif price_gain:
        v = "가격 오차는 조금 작지만 방향 예측력은 없음 → 범위 참고용"
    else:
        v = "단순 예측보다 낫지 않음 → 예상가보다 '범위'만 참고하세요"
    if r["indep"] < 30:
        v += f" (검증 {r['indep']}회뿐이라 우연일 수 있음)"
    return v


def print_accuracy(results):
    print("\n" + "=" * 78)
    print("  ① 과거 검증: 이 방법을 과거에 썼다면 얼마나 맞았나 (학습에 안 쓴 기간만)")
    print("=" * 78)
    print(f"  {'기간':<6}{'검증':>6}{'가격 평균오차':>14}{'변화없음':>9}{'과거추세':>9}"
          f"{'방향 적중':>10}{'항상상승':>9}{'80%범위':>9}{'범위폭':>8}{'ML비중':>8}")
    for label, r in results.items():
        print(f"  {label:<6}{r['indep']:>5}회{r['mape_model']:>13.1%}{r['mape_naive']:>9.1%}"
              f"{r['mape_drift']:>9.1%}{r['dir_model']:>10.1%}{r['always_up']:>9.1%}"
              f"{r['coverage80']:>9.0%}{r['width80']:>8.0%}{r['w']:>8.0%}")
    print("\n  읽는 법")
    print("   • 가격 평균오차: 예측 가격이 실제 가격과 평균 몇 % 차이 났는지 (작을수록 좋음)")
    print("   • 변화없음/과거추세: '지금 가격 그대로'·'과거 중간 상승률'로 찍었을 때의 오차")
    print("   • 80%범위: 실제 가격이 '80% 범위' 안에 들어간 비율 (80% 근처면 범위를 믿을 만함)")
    print("   • ML비중: 과거 성적을 보고 정한 머신러닝 예측 반영 비율")
    print("     (0%면 ML이 도움이 안 돼서 단순 예측만 사용한다는 뜻)")
    print("   • 검증 횟수는 겹치지 않는 기간 수 기준이라, 적을수록 결과가 우연일 수 있음")
    for label, r in results.items():
        print(f"   ▸ {label}: {verdict(r)}")


def print_forecast(name, last_date, price, fc, ctx):
    print("\n" + "=" * 78)
    print(f"  ② {name} 예측  (기준: {last_date} 종가 {won(price)})")
    print("=" * 78)
    print(f"  {'기간':<6}{'목표일(약)':<13}{'예상가(중앙)':>12}{'50% 범위':>22}{'80% 범위':>22}{'상승확률':>8}")
    for label, (h, f) in fc.items():
        target_day = (pd.Timestamp(last_date) + pd.offsets.BDay(h)).date()
        q = price * np.exp(f["q"])
        print(f"  {label:<6}{str(target_day):<13}{won(q[2]):>12}"
              f"{won(q[1]) + ' ~ ' + won(q[3]):>22}{won(q[0]) + ' ~ ' + won(q[4]):>22}"
              f"{f['p_up']:>8.0%}")
    if ctx.get("pe") is not None and np.isfinite(ctx["pe"]):
        print(f"\n  현재 PER(최근 4분기 EPS 기준): {ctx['pe']:.1f}배  "
              f"(분기 실적 {ctx['n_quarters']}개 사용, 최근 발표 {ctx['last_report']:%Y-%m-%d})")
    if ctx.get("fed_rate") is not None:
        print(f"  연준 기준금리 상단: {ctx['fed_rate']:.2f}%")
    print("\n  '80% 범위'는 과거 예측 오차로 계산한 범위입니다. 10번 중 2번 정도는")
    print("  이 범위를 벗어날 수 있고, 예상하지 못한 사건이 생기면 더 크게 벗어날 수 있어요.")
    print("  교육·연구용이며 투자 조언이 아닙니다.")


def save_chart(df, fc, name, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for fname in ("AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"):
        from matplotlib import font_manager
        if any(fname in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fname
            break
    plt.rcParams["axes.unicode_minus"] = False
    hist = df["Close"].iloc[-TRADING_DAYS * 2:]
    last, p0 = hist.index[-1], hist.iloc[-1]
    xs = [last] + [last + pd.offsets.BDay(h) for h, _ in fc.values()]
    q = np.array([[0, 0, 0, 0, 0]] + [f["q"] for _, f in fc.values()])
    band = p0 * np.exp(q)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(hist.index, hist, color="#374151", lw=1.3, label="실제 주가")
    ax.fill_between(xs, band[:, 0], band[:, 4], color="#93c5fd", alpha=0.35, label="80% 범위")
    ax.fill_between(xs, band[:, 1], band[:, 3], color="#3b82f6", alpha=0.35, label="50% 범위")
    ax.plot(xs, band[:, 2], color="#1d4ed8", lw=2, marker="o", label="예상가(중앙)")
    ax.set_title(f"{name}: 향후 주가 예측 범위")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def forecast_all(X, dfk, horizons, progress=print, step=MONTH):
    """기간별 검증 + 현재 예측. progress(문자열)로 진행 상황을 알림."""
    logc = np.log(dfk["Close"])
    scale_daily = X["vol_63"].clip(lower=0.005)
    results, fc = {}, {}
    for months in horizons:
        h = months * MONTH
        label = f"{months}개월"
        if len(X) < MIN_TRAIN + h + TRADING_DAYS:
            progress(f"  {label}: 데이터가 부족해 건너뜀 (--years 를 늘려 보세요)")
            continue
        target = logc.shift(-h) - logc
        scale = scale_daily * np.sqrt(h)
        progress(f"{label} 모델 검증 중… (특징 {X.shape[1]}개)")
        pred, drift, lo80, hi80, z, w = walk_forward(X, target, scale, h, step=step)
        results[label] = evaluate(target, pred, drift, lo80, hi80, h)
        results[label]["w"] = w[1]
        fc[label] = (h, forecast_now(X, target, scale, z, h, w))
    return results, fc


SHORT_MIN_DAYS = 40                                  # 신규 상장 모드 최소 거래일
FULL_MIN_DAYS = MIN_TRAIN + TRADING_DAYS + MONTH     # 일반 ML 모드 최소 거래일


def short_history_forecast(df, horizons, bench=None):
    """상장 후 기간이 짧은 종목용: ML 학습 없이 변동성으로 '움직일 수 있는 범위'만 추정.

    • 하루 변동성 = 최근 가중(EWMA) 변동성과 전체 기간 변동성의 평균
    • 꼬리가 두꺼운 t-분포(자유도 4)로 큰 폭락·급등 가능성을 반영
    • 방향(중앙값)은 '변화 없음'으로 둠 — 짧은 데이터로는 방향을 알 수 없기 때문
    """
    from scipy import stats
    r = np.log(df["Close"]).diff().dropna()
    if len(r) < SHORT_MIN_DAYS:
        raise ValueError(f"거래일이 {len(r)}일뿐이라 범위도 추정하기 어려워요 (최소 {SHORT_MIN_DAYS}일).")
    vol_recent = float(np.sqrt((r ** 2).ewm(alpha=0.06).mean().iloc[-1]))
    vol_all = float(r.std())
    vol = 0.5 * vol_recent + 0.5 * vol_all
    nu = 4
    probs = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    z = stats.t.ppf(probs, nu) * np.sqrt((nu - 2) / nu)        # 분산 1로 맞춘 t-분포
    fc = {}
    for months in horizons:
        h = months * MONTH
        fc[f"{months}개월"] = (h, {"pred": 0.0, "q": z * vol * np.sqrt(h), "p_up": 0.5})
    c = df["Close"]
    info = {
        "days": len(c), "first_date": c.index[0].date(), "first_close": float(c.iloc[0]),
        "since_start": float(c.iloc[-1] / c.iloc[0] - 1),
        "ret_1m": float(c.iloc[-1] / c.iloc[-min(22, len(c))] - 1),
        "vol_annual": vol * np.sqrt(TRADING_DAYS),
        "high": float(c.max()), "low": float(c.min()),
    }
    if bench is not None:
        b = np.log(bench.reindex(c.index).ffill()).diff().dropna()
        rr = r.reindex(b.index).dropna()
        b = b.reindex(rr.index)
        if len(rr) > 20 and b.var() > 0:
            info["beta"] = float(rr.cov(b) / b.var())
            info["bench_vol_annual"] = float(b.std() * np.sqrt(TRADING_DAYS))
    return fc, info


def prepare(ticker, df, ex, years, fund_key, use_events):
    X, core_cols, ctx = build_all(ticker, df, ex, years, fund_key, use_events)
    keep = X[core_cols].notna().all(axis=1)
    return X[keep], df[keep], ctx


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="1·3·6개월 뒤 주가 예측 (머신러닝)")
    ap.add_argument("ticker", nargs="?", help="예: AAPL, NVDA, QQQ, 005930.KS")
    ap.add_argument("--csv", help="가격 CSV (Date,Open,High,Low,Close,Volume)")
    ap.add_argument("--demo", action="store_true", help="가상 데이터로 실행 (인터넷 불필요)")
    ap.add_argument("--years", type=int, default=15, help="사용할 과거 기간(년), 기본 15")
    ap.add_argument("--horizons", default="1,3,6", help="예측 기간(개월), 예: 1,3,6,12")
    ap.add_argument("--fund-key", default=os.environ.get("ALPHAVANTAGE_API_KEY"),
                    help="Alpha Vantage 키 (PER·실적 성장률 등 재무 정보)")
    ap.add_argument("--no-events", action="store_true", help="가격 정보만 사용")
    ap.add_argument("--chart", default="forecast.png", help="차트 파일 이름")
    a = ap.parse_args()

    ex = exchange_for(a.ticker or "")
    if a.demo:
        df, name = make_demo_data(n_days=3800), "DEMO(가상)"
    elif a.csv:
        df, name = load_csv(a.csv), (a.ticker or a.csv).upper()
    elif a.ticker:
        df, name = load_yahoo(a.ticker, a.years, ex), a.ticker.upper()
    else:
        ap.error("종목 코드, --csv 파일, 또는 --demo 중 하나를 주세요")
    print(f"{name}: {len(df)}일치 가격 ({df.index[0].date()} ~ {df.index[-1].date()})")

    X, dfk, ctx = prepare(a.ticker, df, ex, a.years, a.fund_key,
                          use_events=not (a.demo or a.no_events))
    results, fc = forecast_all(X, dfk, [int(m) for m in a.horizons.split(",")])

    if not results:
        sys.exit("예측할 수 있는 기간이 없습니다. --years 를 늘려 보세요.")
    print_accuracy(results)
    print_forecast(name, dfk.index[-1].date(), dfk["Close"].iloc[-1], fc, ctx)
    save_chart(dfk, fc, name, a.chart)
    print(f"  차트 저장: {a.chart}")


if __name__ == "__main__":
    main()
