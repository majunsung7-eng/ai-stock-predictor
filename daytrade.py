"""데이트레이딩 워크플로 도구 — 준비 → 계획 → 검증·복기.

수익을 보장하지 않습니다. 이 모듈의 목적은 '들어가기 전에 매매를 시험해 보는 것'이고,
주문을 넣거나 바꾸거나 취소하는 기능은 없습니다. 무엇을 사라는 신호도 주지 않습니다.
"""
from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

NY = "America/New_York"
OPEN_MIN, CLOSE_MIN = 9 * 60 + 30, 16 * 60

SECTOR_ETF = {
    "Technology": "XLK", "Information Technology": "XLK", "Communication Services": "XLC",
    "Consumer Cyclical": "XLY", "Consumer Discretionary": "XLY", "Consumer Defensive": "XLP",
    "Consumer Staples": "XLP", "Energy": "XLE", "Financial Services": "XLF", "Financials": "XLF",
    "Healthcare": "XLV", "Health Care": "XLV", "Industrials": "XLI", "Basic Materials": "XLB",
    "Materials": "XLB", "Real Estate": "XLRE", "Utilities": "XLU",
}


# ==========================================================================
# 데이터
# ==========================================================================
def _norm(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    df.index = idx.tz_convert(NY)
    return df.sort_index()


def regular_session(df: pd.DataFrame) -> pd.DataFrame:
    m = df.index.hour * 60 + df.index.minute
    return df[(m >= OPEN_MIN) & (m < CLOSE_MIN)]


def load_intraday(ticker: str, interval: str = "5m", period: str = "60d") -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(ticker, period=period, interval=interval, prepost=False,
                      auto_adjust=False, progress=False, threads=False)
    if raw is None or raw.empty:
        raise ValueError(f"{ticker} 분봉 데이터를 받지 못했어요")
    return regular_session(_norm(raw.dropna(how="all")))


def load_daily(ticker: str, period: str = "6mo") -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(ticker, period=period, interval="1d", auto_adjust=False,
                      progress=False, threads=False)
    if raw is None or raw.empty:
        raise ValueError(f"{ticker} 일봉을 받지 못했어요")
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna()


def demo_intraday(days: int = 40, interval_min: int = 5, seed: int = 3, start: float = 100.0, trend: float = 0.0006) -> pd.DataFrame:
    """인터넷 없이 연습할 수 있는 가짜 5분봉 (장중 U자형 변동성, 약한 추세일 섞음)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp("2026-11-27"), periods=days)
    rows, px = [], start
    n = (CLOSE_MIN - OPEN_MIN) // interval_min
    for d in dates:
        px *= math.exp(rng.normal(0, 0.012))           # 갭
        drift = rng.normal(0, trend) if trend else 0.0  # 그날 추세 (0이면 순수 무작위)
        for i in range(n):
            u = 1.6 - 1.2 * math.sin(math.pi * i / n)  # 장 시작·마감에 변동성 큼
            o = px
            c = o * math.exp(drift + rng.normal(0, 0.0018 * u))
            h = max(o, c) * math.exp(abs(rng.normal(0, 0.0009 * u)))
            l = min(o, c) * math.exp(-abs(rng.normal(0, 0.0009 * u)))
            v = rng.lognormal(10, 0.4) * u
            t = pd.Timestamp(d.date()).tz_localize(NY) + pd.Timedelta(minutes=OPEN_MIN + i * interval_min)
            rows.append((t, o, h, l, c, v))
            px = c
    df = pd.DataFrame(rows, columns=["t", "Open", "High", "Low", "Close", "Volume"]).set_index("t")
    return df


def interval_minutes(df: pd.DataFrame) -> int:
    d = pd.Series(df.index).diff().dropna()
    d = d[d < pd.Timedelta(hours=2)]
    return int(d.mode().iloc[0].total_seconds() // 60) if len(d) else 5


def sessions(df: pd.DataFrame) -> list[pd.DataFrame]:
    return [g for _, g in df.groupby(df.index.date) if len(g)]


def add_vwap(day: pd.DataFrame) -> pd.Series:
    tp = (day["High"] + day["Low"] + day["Close"]) / 3
    v = day["Volume"].replace(0, np.nan).fillna(0)
    cum_v = v.cumsum().replace(0, np.nan)
    return ((tp * v).cumsum() / cum_v).fillna(tp)


# ==========================================================================
# ① 준비 — 데이터 점검 / 상대강도 / 실적 / 스크리닝
# ==========================================================================
def data_quality(df: pd.DataFrame, now: pd.Timestamp | None = None) -> dict:
    """이 데이터로 판단해도 되는지 점검. issues 가 비어 있지 않으면 해석에 주의."""
    issues, step = [], interval_minutes(df)
    expected = (CLOSE_MIN - OPEN_MIN) // step
    per_day = df.groupby(df.index.date).size()
    now = now or pd.Timestamp.now(tz=NY)
    live = per_day.index[-1] == now.date() and now.hour * 60 + now.minute < CLOSE_MIN + 15
    if live:  # 오늘 장이 아직 진행 중이면 봉이 적은 게 정상
        per_day = per_day.iloc[:-1]
    short_days = per_day[per_day < expected * 0.95]
    # 반일장(13시 마감)은 정상이므로 따로 셈
    half = short_days[(short_days >= expected * 0.5) & (short_days <= expected * 0.6)]
    broken = short_days.drop(half.index)
    dup = int(df.index.duplicated().sum())
    bad = int(((df["High"] < df[["Open", "Close"]].max(axis=1)) |
               (df["Low"] > df[["Open", "Close"]].min(axis=1)) | (df["Low"] <= 0)).sum())
    zero_v = int((df["Volume"] <= 0).sum())
    flat = int(((df["High"] == df["Low"]) & (df["Volume"] <= 0)).sum())
    missing = int((expected - per_day.clip(upper=expected)).sum())
    total = expected * len(per_day)
    age_h = (now - df.index[-1]).total_seconds() / 3600

    if len(per_day) < 10:
        issues.append(f"거래일이 {len(per_day)}일뿐이라 검증하기엔 짧아요")
    if len(broken):
        issues.append(f"봉이 빠진 날 {len(broken)}일 (예: {', '.join(map(str, list(broken.index)[:3]))})")
    if dup:
        issues.append(f"같은 시각 봉 중복 {dup}개")
    if bad:
        issues.append(f"고가·저가가 시가·종가와 안 맞는 봉 {bad}개")
    if zero_v > len(df) * 0.02:
        issues.append(f"거래량 0인 봉 {zero_v}개 ({zero_v / len(df):.1%}) — 유동성이 낮거나 데이터 공백")
    if age_h > 96:
        issues.append(f"마지막 봉이 {age_h / 24:.0f}일 전이에요 — 오늘 판단에 쓰기엔 오래됐어요")
    miss_pct = missing / total if total else 1
    verdict = "사용 가능" if not issues else ("주의" if miss_pct < 0.05 and not bad and not dup else "사용 비추천")
    return {
        "verdict": verdict, "issues": issues, "interval_min": step, "days": int(len(per_day)),
        "bars": int(len(df)), "expected_per_day": expected, "missing_bars": missing,
        "missing_pct": miss_pct, "half_days": int(len(half)), "zero_volume_bars": zero_v,
        "flat_bars": flat, "duplicates": dup, "bad_ohlc": bad,
        "first": str(df.index[0]), "last": str(df.index[-1]), "last_age_hours": age_h, "live_today": bool(live),
    }


def returns_table(closes: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for name, c in closes.items():
        c = c.dropna()
        r = {"종목": name}
        for k in (1, 5, 20):
            r[f"{k}일"] = c.iloc[-1] / c.iloc[-1 - k] - 1 if len(c) > k else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index("종목")


def relative_strength(tbl: pd.DataFrame, me: str, sector: str | None, market: str = "SPY") -> list[str]:
    notes = []
    for k in ("1일", "5일", "20일"):
        a = tbl.loc[me, k]
        m = tbl.loc[market, k] if market in tbl.index else np.nan
        s = tbl.loc[sector, k] if sector and sector in tbl.index else np.nan
        part = [f"{k}: {me} {a:+.1%}"]
        if not np.isnan(s):
            part.append(f"섹터 대비 {a - s:+.1%}p")
        if not np.isnan(m):
            part.append(f"시장 대비 {a - m:+.1%}p")
        notes.append(", ".join(part))
    if me == market:
        notes.append("→ 시장 지수(ETF) 자체라 시장 대비 비교는 의미가 없어요")
        return notes
    a, m = tbl.loc[me, "5일"], tbl.loc[market, "5일"] if market in tbl.index else np.nan
    s = tbl.loc[sector, "5일"] if sector and sector in tbl.index else np.nan
    if not np.isnan(m):
        lead = (a > m) + (np.isnan(s) or a > s)
        notes.append("→ 5일 기준 " + ("시장·섹터보다 강함" if lead == 2 else "시장·섹터보다 약함" if lead == 0 else "강·약 섞임"))
    return notes


def catalyst_check(ticker: str, today: pd.Timestamp | None = None) -> dict:
    """실적 발표일 확인. 발표 전후 1~2일은 갭 위험이 커서 셋업이 무력해질 수 있어요."""
    import yfinance as yf
    today = (today or pd.Timestamp.now(tz=NY)).normalize()
    out = {"next": None, "last": None, "days_to_next": None, "warning": None, "source": "yfinance"}
    try:
        e = yf.Ticker(ticker).get_earnings_dates(limit=12)
    except Exception as ex:  # noqa: BLE001
        out["warning"] = f"실적 일정을 확인하지 못했어요 ({ex}). 직접 확인하세요."
        return out
    if e is None or e.empty:
        out["warning"] = "실적 일정 데이터가 없어요 (ETF·신규 상장일 수 있음). 직접 확인하세요."
        return out
    idx = pd.DatetimeIndex(e.index).tz_convert(NY) if pd.DatetimeIndex(e.index).tz else pd.DatetimeIndex(e.index).tz_localize(NY)
    fut, past = idx[idx.normalize() >= today], idx[idx.normalize() < today]
    if len(fut):
        nx = fut.min()
        out["next"] = str(nx)
        out["days_to_next"] = int(np.busday_count(today.date(), nx.date()))
        if out["days_to_next"] <= 1:
            out["warning"] = "⚠️ 실적 발표가 오늘·내일이에요. 발표 직후 갭으로 손절가가 의미 없어질 수 있어요."
        elif out["days_to_next"] <= 3:
            out["warning"] = "실적 발표가 3거래일 안에 있어요. 보유 기간을 그 전으로 제한하세요."
    if len(past):
        out["last"] = str(past.max())
    return out


def day_screen(data: dict[str, pd.DataFrame], min_price=5.0, min_dollar_vol=20e6,
               min_gap=0.02, min_rvol=1.5, top=30) -> pd.DataFrame:
    """일봉 기준 데이트레이딩 후보: 갭 + 상대 거래량 + 변동성. (매수 추천이 아니라 '볼 만한 목록')"""
    rows = []
    for t, d in data.items():
        if d is None or len(d) < 25:
            continue
        c, o, v = d["Close"], d["Open"], d["Volume"]
        prev = c.iloc[-2]
        tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(), (d["Low"] - c.shift()).abs()], axis=1).max(axis=1)
        atrp = tr.rolling(14).mean().iloc[-1] / prev
        rvol = v.iloc[-1] / v.iloc[-21:-1].mean()
        dvol = (c * v).iloc[-21:-1].mean()
        gap = o.iloc[-1] / prev - 1
        day = c.iloc[-1] / o.iloc[-1] - 1
        if c.iloc[-1] < min_price or dvol < min_dollar_vol:
            continue
        if abs(gap) < min_gap and rvol < min_rvol:
            continue
        rows.append({"종목": t, "종가": c.iloc[-1], "갭": gap, "시가 이후": day, "상대거래량": rvol,
                     "ATR%": atrp, "평균 거래대금($M)": dvol / 1e6, "날짜": str(d.index[-1].date())})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["점수"] = out["갭"].abs().rank(pct=True) + out["상대거래량"].rank(pct=True) + out["ATR%"].rank(pct=True) * 0.5
    return out.sort_values("점수", ascending=False).head(top).reset_index(drop=True)


# ==========================================================================
# 셋업 (버전 관리) 과 신호
# ==========================================================================
SETUP_TYPES = {
    "ORB": "시가 범위 돌파 — 장 시작 N분 고가(숏이면 저가)를 종가로 넘으면 신호, 손절은 범위 반대편",
    "VWAP_RECLAIM": "VWAP 되찾기 — VWAP 아래에 k봉 이상 있다가 종가로 다시 올라서면 신호, 손절은 최근 k봉 저가",
    "PULLBACK": "추세 눌림 — 시가 대비 상승 중 VWAP 근처까지 눌렸다가 직전 봉 고가를 넘으면 신호, 손절은 눌림 저점",
}


@dataclass
class Setup:
    name: str = "내 ORB"
    version: int = 1
    type: str = "ORB"
    side: str = "long"            # long | short (ORB만 숏 지원)
    or_minutes: int = 15          # ORB 범위 길이
    k_bars: int = 3               # VWAP_RECLAIM / PULLBACK 확인 봉 수
    earliest: str = "09:45"       # 이 시각 이후 신호만
    latest: str = "11:30"         # 이 시각 이후 새 진입 안 함
    target_r: float = 2.0         # 목표 = 위험의 몇 배
    time_exit: str = "15:50"      # 이 시각엔 무조건 청산
    max_chase_r: float = 0.3      # 신호가보다 이만큼(R) 넘게 비싸게 열리면 진입 포기
    min_risk_pct: float = 0.002   # 손절폭이 가격의 0.2%보다 작으면 무시 (잡음)
    max_trades_per_day: int = 1
    notes: str = ""
    changelog: list = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @staticmethod
    def from_json(s: str) -> "Setup":
        d = json.loads(s)
        return Setup(**{k: v for k, v in d.items() if k in Setup.__dataclass_fields__})

    def bumped(self, change: str) -> "Setup":
        d = asdict(self)
        d["version"] = self.version + 1
        d["changelog"] = list(self.changelog) + [f"v{self.version + 1}: {change}"]
        return Setup(**d)


def _hm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def find_signals(day: pd.DataFrame, s: Setup) -> list[dict]:
    """하루치 봉에서 셋업 조건이 '종가로 확정'된 봉을 찾습니다. 미래 봉은 보지 않아요."""
    mins = day.index.hour * 60 + day.index.minute
    vwap = add_vwap(day)
    hi, lo, cl, op = day["High"].values, day["Low"].values, day["Close"].values, day["Open"].values
    out = []
    e, l = _hm(s.earliest), _hm(s.latest)
    step = interval_minutes(day) if len(day) > 2 else 5
    if s.type == "ORB":
        in_or = mins < OPEN_MIN + s.or_minutes
        if in_or.sum() == 0 or in_or.all():
            return out
        orh, orl = hi[in_or].max(), lo[in_or].min()
        for i in np.where(~in_or)[0]:
            m = mins[i] + step   # 봉이 끝난 시각
            if m < e or m > l:
                continue
            if s.side == "long" and cl[i] > orh:
                out.append({"i": i, "side": "long", "trigger": orh, "stop": orl, "why": f"종가 {cl[i]:.2f} > 시가범위 고가 {orh:.2f}"})
                break
            if s.side == "short" and cl[i] < orl:
                out.append({"i": i, "side": "short", "trigger": orl, "stop": orh, "why": f"종가 {cl[i]:.2f} < 시가범위 저가 {orl:.2f}"})
                break
    elif s.type == "VWAP_RECLAIM":
        below = cl < vwap.values
        for i in range(s.k_bars, len(day)):
            m = mins[i] + step
            if m < e or m > l:
                continue
            if below[i - s.k_bars:i].all() and cl[i] > vwap.values[i]:
                out.append({"i": i, "side": "long", "trigger": cl[i], "stop": lo[i - s.k_bars:i + 1].min(),
                            "why": f"VWAP 아래 {s.k_bars}봉 후 종가 {cl[i]:.2f}가 VWAP {vwap.values[i]:.2f} 위로"})
                if len(out) >= s.max_trades_per_day:
                    break
    elif s.type == "PULLBACK":
        for i in range(s.k_bars + 1, len(day)):
            m = mins[i] + step
            if m < e or m > l:
                continue
            up_day = cl[i] > op[0] * 1.003
            win = slice(i - s.k_bars, i)
            touched = (lo[win] <= vwap.values[win] * 1.002).any()
            if up_day and touched and cl[i] > hi[i - 1] and cl[i] > vwap.values[i]:
                out.append({"i": i, "side": "long", "trigger": hi[i - 1], "stop": lo[win].min(),
                            "why": f"상승일 VWAP 근처 눌림 후 직전 고가 {hi[i - 1]:.2f} 돌파"})
                if len(out) >= s.max_trades_per_day:
                    break
    return out[: s.max_trades_per_day]


# ==========================================================================
# ② 계획 — 실제로 받을 수 있는 진입가, 무효화, 목표, 시간 청산, 수량, 노출
# ==========================================================================
def plan_trade(side: str, trigger: float, stop: float, target_r: float = 2.0,
               slip_bps: float = 5.0, next_open: float | None = None, max_chase_r: float = 0.3) -> dict:
    """신호가(trigger)와 '실제로 체결될 법한 가격'을 구분합니다."""
    sgn = 1 if side == "long" else -1
    if sgn * (trigger - stop) <= 0:
        return {"ok": False, "why": "손절가가 진입 방향의 반대편에 있어야 해요 (롱: 손절 < 진입)"}
    # 신호는 봉 종가로 확정 → 실제 진입은 다음 봉 시가(+불리한 미끄러짐)
    ref = next_open if next_open is not None else trigger
    entry = ref * (1 + sgn * slip_bps / 1e4)
    risk = sgn * (entry - stop)
    plan_risk = sgn * (trigger - stop)
    chase = sgn * (entry - trigger) / plan_risk
    if risk <= 0:
        return {"ok": False, "why": "시가가 이미 손절가를 넘어 열렸어요 — 계획 무효"}
    res = {
        "ok": True, "side": side, "trigger": trigger, "entry": entry, "stop": stop,
        "risk_per_share": risk, "chase_r": chase,
        "targets": {f"{r}R": entry + sgn * r * risk for r in (1, target_r, max(3.0, target_r + 1))},
        "target": entry + sgn * target_r * risk,
    }
    if chase > max_chase_r:
        res.update(ok=False, why=f"신호가보다 {chase:.2f}R 비싸게 체결될 상황 — 추격 한도 {max_chase_r}R 초과로 진입 포기")
    return res


def position_size(account: float, risk_pct: float, entry: float, stop: float,
                  max_pos_pct: float = 25.0, buying_power: float | None = None,
                  fractional: bool = False, commission_per_share: float = 0.0) -> dict:
    per = abs(entry - stop) + 2 * commission_per_share
    if per <= 0 or entry <= 0:
        return {"shares": 0, "why": "진입가와 손절가가 같아요"}
    risk_budget = account * risk_pct / 100
    raw = risk_budget / per
    caps = {"위험 한도": raw, "포지션 비중 한도": account * max_pos_pct / 100 / entry}
    if buying_power is not None:
        caps["매수 가능 금액"] = buying_power / entry
    limit_name = min(caps, key=caps.get)
    sh = caps[limit_name]
    sh = math.floor(sh * 10_000) / 10_000 if fractional else math.floor(sh)
    return {
        "shares": sh, "position_value": sh * entry, "risk_dollars": sh * per,
        "risk_pct_actual": sh * per / account * 100, "limited_by": limit_name,
        "why": "" if sh > 0 else "한도 안에서 1주도 살 수 없어요 (소수점 주문을 켜거나 손절폭을 확인하세요)",
    }


def exposure_check(positions: pd.DataFrame, account: float, max_total_risk_pct=3.0,
                   max_positions=4, max_gross_pct=100.0, max_same_sector=2) -> dict:
    """동시에 들고 있는 포지션이 한도를 넘는지. positions 열: 종목, 방향, 진입가, 손절가, 수량, 섹터"""
    p = positions.dropna(subset=["종목"]).copy()
    p = p[p["종목"].astype(str).str.strip() != ""]
    if p.empty:
        return {"table": p, "violations": [], "total_risk_pct": 0.0, "gross_pct": 0.0}
    for c in ("진입가", "손절가", "수량"):
        p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0)
    p["위험($)"] = (p["진입가"] - p["손절가"]).abs() * p["수량"]
    p["금액($)"] = p["진입가"] * p["수량"]
    tr = p["위험($)"].sum() / account * 100
    gross = p["금액($)"].sum() / account * 100
    v = []
    if len(p) > max_positions:
        v.append(f"동시 포지션 {len(p)}개 > 한도 {max_positions}개")
    if tr > max_total_risk_pct:
        v.append(f"합계 위험 {tr:.2f}% > 한도 {max_total_risk_pct}%")
    if gross > max_gross_pct:
        v.append(f"총 노출 {gross:.0f}% > 한도 {max_gross_pct:.0f}%")
    if "섹터" in p:
        sec = p["섹터"].fillna("").astype(str)
        for s, n in sec[sec != ""].value_counts().items():
            if n > max_same_sector:
                v.append(f"같은 섹터({s}) {n}개 > 한도 {max_same_sector}개 — 사실상 한 번에 같이 움직여요")
    longs = p[p["방향"].astype(str).str.lower().str.startswith(("l", "롱", "매수"))]
    if len(longs) == len(p) and len(p) >= 3:
        v.append("모두 같은 방향(롱)이에요 — 시장이 한 번 빠지면 동시에 손절될 수 있어요")
    return {"table": p, "violations": v, "total_risk_pct": tr, "gross_pct": gross}


# ==========================================================================
# ③ 검증 — 리플레이 / 백테스트 / 체결 비용 / 재표집 / 판정
# ==========================================================================
def replay_trade(day: pd.DataFrame, i_entry: int, side: str, entry: float, stop: float,
                 target: float, time_exit: str = "15:50", slip_bps: float = 5.0,
                 commission_per_share: float = 0.0) -> dict:
    """진입 봉부터 한 봉씩 진행. 한 봉 안에서 손절가·목표가를 둘 다 건드리면 순서를 알 수 없으므로
    '손절 먼저'와 '목표 먼저' 두 결과를 모두 기록합니다."""
    sgn = 1 if side == "long" else -1
    risk = sgn * (entry - stop)
    te = _hm(time_exit)
    mins = day.index.hour * 60 + day.index.minute
    o, h, l, c = (day[k].values for k in ("Open", "High", "Low", "Close"))
    def slip(px):  # 손절·시간 청산은 시장가라 불리하게 미끄러짐, 목표가는 지정가라 그대로
        return px * (1 - sgn * slip_bps / 1e4)
    res = {"ambiguous": False, "bars_held": 0}
    for j in range(i_entry, len(day)):
        res["bars_held"] = j - i_entry + 1
        if mins[j] >= te:
            px = slip(o[j])
            res.update(reason="시간 청산", exit=px, exit_time=str(day.index[j]))
            break
        # 봉 시작이 이미 손절/목표 너머 (갭) → 시가에 체결
        if j > i_entry and sgn * (o[j] - stop) <= 0:
            res.update(reason="손절(갭)", exit=slip(o[j]), exit_time=str(day.index[j]))
            break
        if j > i_entry and sgn * (o[j] - target) >= 0:
            res.update(reason="목표(갭)", exit=o[j], exit_time=str(day.index[j]))
            break
        hit_sl = (l[j] <= stop) if side == "long" else (h[j] >= stop)
        hit_tp = (h[j] >= target) if side == "long" else (l[j] <= target)
        if hit_sl and hit_tp:
            res["ambiguous"] = True
            res.update(reason="손절(같은 봉에 목표도)", exit=slip(stop), exit_time=str(day.index[j]),
                       alt_exit=target)
            break
        if hit_sl:
            res.update(reason="손절", exit=slip(stop), exit_time=str(day.index[j]))
            break
        if hit_tp:
            res.update(reason="목표", exit=target, exit_time=str(day.index[j]))
            break
    else:
        res.update(reason="장 마감", exit=slip(c[-1]), exit_time=str(day.index[-1]))
    cost = 2 * commission_per_share
    res["pnl_ps"] = sgn * (res["exit"] - entry) - cost
    res["R"] = res["pnl_ps"] / risk
    alt = res.get("alt_exit")
    res["R_target_first"] = ((sgn * (alt - entry) - cost) / risk) if alt is not None else res["R"]
    res["R_stop_first"] = res["R"]
    return res


def backtest(df: pd.DataFrame, s: Setup, slip_bps: float = 5.0, commission_per_share: float = 0.0) -> pd.DataFrame:
    """저장된 분봉에서 셋업을 날마다 다시 돌립니다. 신호 봉 '다음 봉 시가'에 진입 (미래 정보 없음)."""
    rows = []
    for day in sessions(df):
        for sig in find_signals(day, s):
            i = sig["i"] + 1
            if i >= len(day):
                continue
            p = plan_trade(sig["side"], sig["trigger"], sig["stop"], s.target_r, slip_bps,
                           next_open=float(day["Open"].iloc[i]), max_chase_r=s.max_chase_r)
            base = {"날짜": str(day.index[0].date()), "신호시각": str(day.index[sig["i"]].time())[:5],
                    "방향": sig["side"], "신호가": sig["trigger"], "손절가": sig["stop"], "이유": sig["why"]}
            if not p["ok"]:
                rows.append({**base, "결과": "진입 포기", "사유": p["why"], "R": np.nan,
                             "R_손절먼저": np.nan, "R_목표먼저": np.nan})
                continue
            if p["risk_per_share"] / p["entry"] < s.min_risk_pct:
                rows.append({**base, "결과": "진입 포기", "사유": "손절폭이 너무 좁음(잡음 수준)", "R": np.nan,
                             "R_손절먼저": np.nan, "R_목표먼저": np.nan})
                continue
            r = replay_trade(day, i, sig["side"], p["entry"], sig["stop"], p["target"], s.time_exit,
                             slip_bps, commission_per_share)
            rows.append({**base, "진입가": p["entry"], "추격(R)": p["chase_r"], "목표가": p["target"],
                         "결과": r["reason"], "청산가": r["exit"], "청산시각": r["exit_time"][11:16],
                         "보유봉": r["bars_held"], "R": r["R"], "R_손절먼저": r["R_stop_first"],
                         "R_목표먼저": r["R_target_first"], "애매한 봉": r["ambiguous"], "사유": ""})
    return pd.DataFrame(rows)


def summarize(trades: pd.DataFrame, col: str = "R") -> dict:
    t = trades.dropna(subset=[col]) if len(trades) else trades
    r = t[col].values if len(t) else np.array([])
    if len(r) == 0:
        return {"n": 0}
    eq = np.cumsum(r)
    dd = (eq - np.maximum.accumulate(np.r_[0, eq])[1:]).min()
    wins, losses = r[r > 0], r[r <= 0]
    rng = np.random.default_rng(0)
    boot = rng.choice(r, size=(5000, len(r)), replace=True).mean(axis=1)
    return {
        "n": int(len(r)), "skipped": int(trades[col].isna().sum()) if len(trades) else 0,
        "win_rate": float((r > 0).mean()), "avg_R": float(r.mean()),
        "avg_win": float(wins.mean()) if len(wins) else 0.0, "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf"),
        "total_R": float(r.sum()), "max_dd_R": float(dd),
        "ci_low": float(np.percentile(boot, 5)), "ci_high": float(np.percentile(boot, 95)),
        "ambiguous": int(trades.get("애매한 봉", pd.Series(dtype=bool)).fillna(False).sum()),
    }


def fill_review(trades: pd.DataFrame) -> dict:
    """신호가 대비 실제 진입가가 얼마나 불리했는지, 비용이 위험(R)의 몇 %를 먹는지."""
    t = trades.dropna(subset=["진입가"]) if "진입가" in trades else pd.DataFrame()
    if t.empty:
        return {"n": 0}
    sgn = np.where(t["방향"] == "long", 1, -1)
    slip = sgn * (t["진입가"] - t["신호가"]) / t["신호가"] * 1e4
    return {"n": int(len(t)), "entry_slip_bps_med": float(np.median(slip)),
            "entry_slip_bps_p90": float(np.percentile(slip, 90)),
            "chase_R_med": float(t["추격(R)"].median()), "chase_R_max": float(t["추격(R)"].max()),
            "skipped_chase": int((trades.get("사유", pd.Series(dtype=str)).astype(str).str.contains("추격")).sum())}


def resample_equity(r: np.ndarray, n_ahead: int = 100, n_paths: int = 10_000, seed: int = 1) -> dict:
    """지금까지의 결과(R)를 무작위로 다시 뽑아 '앞으로 n번 매매하면' 자산이 어떻게 흩어질지 봅니다.
    과거 결과가 미래에도 같은 분포라는 가정 위의 그림일 뿐, 예측이 아니에요."""
    r = np.asarray(r, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) < 5:
        return {"ok": False}
    rng = np.random.default_rng(seed)
    paths = rng.choice(r, size=(n_paths, n_ahead), replace=True).cumsum(axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.zeros((n_paths, 1)), paths], axis=1), axis=1)[:, 1:]
    dd = (paths - peak).min(axis=1)
    band = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    return {"ok": True, "band": band, "final": paths[:, -1], "max_dd": dd,
            "p_loss": float((paths[:, -1] < 0).mean()),
            "p_dd10": float((dd <= -10).mean()), "p_dd20": float((dd <= -20).mean()),
            "final_pct": np.percentile(paths[:, -1], [5, 50, 95])}


def strategy_decision(stats: dict, stats_target_first: dict | None = None, min_n: int = 30) -> tuple[str, list[str]]:
    """계속 / 수정 / 중지 / 폐기 — 기준을 미리 정해 두고 감정 없이 판단하기 위한 규칙."""
    why = []
    n = stats.get("n", 0)
    if n == 0:
        return "판단 불가", ["매매 기록이 없어요"]
    why.append(f"매매 {n}건, 승률 {stats['win_rate']:.0%}, 평균 {stats['avg_R']:+.2f}R, "
               f"평균의 90% 범위 {stats['ci_low']:+.2f}R ~ {stats['ci_high']:+.2f}R, 최대 낙폭 {stats['max_dd_R']:.1f}R")
    if stats_target_first and stats_target_first.get("n"):
        gap = stats_target_first["avg_R"] - stats["avg_R"]
        if gap > 0.1:
            why.append(f"애매한 봉 해석에 따라 평균이 {gap:+.2f}R 달라져요 — 더 짧은 봉(1분)으로 다시 확인하세요")
    if n < min_n:
        why.append(f"{min_n}건 미만이라 우연과 실력을 구분할 수 없어요. 규칙을 바꾸지 말고 표본을 더 모으세요.")
        return "계속 (표본 부족)", why
    if stats["ci_low"] > 0 and stats["max_dd_R"] > -15:
        why.append("평균의 하한도 0보다 커요. 다만 과거 데이터 기준이니 소액 모의 매매로 먼저 확인하세요.")
        return "계속", why
    if stats["avg_R"] > 0:
        why.append("평균은 플러스지만 우연일 가능성을 배제할 수 없어요. 규칙 하나만 바꿔 버전을 올리고 다시 검증하세요.")
        return "수정", why
    if stats["avg_R"] > -0.15 or n < 2 * min_n:
        why.append("평균이 0 이하예요. 실전·모의 매매를 멈추고 셋업 가정부터 다시 보세요.")
        return "중지", why
    why.append("표본이 충분한데도 평균이 뚜렷하게 마이너스예요. 이 셋업은 버리는 게 맞아요.")
    return "폐기", why


# ==========================================================================
# 매매 일지 — 체결 내역 CSV 가져오기 (Alpaca·토스·일반 형식)
# ==========================================================================
_COLS = {
    "symbol": ("symbol", "ticker", "종목", "종목코드", "심볼"),
    "side": ("side", "구분", "매매구분", "방향", "action"),
    "qty": ("filled_qty", "qty", "quantity", "수량", "체결수량"),
    "price": ("filled_avg_price", "price", "avg_price", "체결가", "체결단가", "가격"),
    "time": ("filled_at", "transaction_time", "time", "timestamp", "date", "체결시각", "일시", "날짜"),
    "fee": ("fee", "commission", "수수료"),
}


def import_fills(file_bytes: bytes) -> pd.DataFrame:
    txt = file_bytes.decode("utf-8-sig", errors="replace")
    raw = pd.read_csv(io.StringIO(txt))
    low = {c.lower().strip(): c for c in raw.columns}
    pick = {}
    for k, names in _COLS.items():
        for n in names:
            if n.lower() in low:
                pick[k] = low[n.lower()]
                break
    miss = [k for k in ("symbol", "side", "qty", "price") if k not in pick]
    if miss:
        raise ValueError(f"필요한 열을 못 찾았어요: {miss}. 있는 열: {list(raw.columns)}")
    df = pd.DataFrame({k: raw[v] for k, v in pick.items()})
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").abs()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["fee"] = pd.to_numeric(df["fee"], errors="coerce").fillna(0) if "fee" in df else 0.0
    s = df["side"].astype(str).str.lower()
    df["side"] = np.where(s.str.contains("buy|매수|long|b$"), "buy", np.where(s.str.contains("sell|매도|short|s$"), "sell", "?"))
    df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True) if "time" in df else pd.NaT
    df = df.dropna(subset=["qty", "price"])
    df = df[df["side"] != "?"].sort_values("time", kind="stable").reset_index(drop=True)
    return df


def round_trips(fills: pd.DataFrame) -> pd.DataFrame:
    """선입선출로 매수·매도를 짝지어 매매 1건씩으로 묶습니다 (숏 포함)."""
    out = []
    for sym, g in fills.groupby("symbol", sort=False):
        lots = []  # (qty signed, price, time, fee_per_share)
        for _, f in g.iterrows():
            q = f["qty"] if f["side"] == "buy" else -f["qty"]
            fee_ps = f["fee"] / f["qty"] if f["qty"] else 0
            while q != 0 and lots and np.sign(lots[0][0]) != np.sign(q):
                lq, lp, lt, lf = lots[0]
                m = min(abs(q), abs(lq))
                sgn = np.sign(lq)
                out.append({"종목": sym, "방향": "long" if sgn > 0 else "short", "수량": m,
                            "진입가": lp, "청산가": f["price"], "진입시각": lt, "청산시각": f["time"],
                            "손익($)": sgn * (f["price"] - lp) * m - (lf + fee_ps) * m})
                lq -= sgn * m
                q += sgn * m
                if lq == 0:
                    lots.pop(0)
                else:
                    lots[0] = (lq, lp, lt, lf)
            if q != 0:
                lots.append((q, f["price"], f["time"], fee_ps))
    t = pd.DataFrame(out)
    if not t.empty:
        t["보유(분)"] = (pd.to_datetime(t["청산시각"]) - pd.to_datetime(t["진입시각"])).dt.total_seconds() / 60
    return t
