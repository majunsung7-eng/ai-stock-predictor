"""
토스증권 Open API — 조회 전용(READ-ONLY) 클라이언트

이 파일은 '조회'만 합니다. 주문 생성·정정·취소, 조건주문 같은 기능은
일부러 넣지 않았고, GET 이외의 요청은 토큰 발급 하나만 허용합니다.

필요한 것 (토스증권 PC 웹 → 설정 → Open API):
  1) client_id · client_secret 발급
  2) '허용 IP 관리'에 이 프로그램을 실행하는 컴퓨터의 공인 IP 등록

키는 코드에 적지 말고, 이 폴더의 .streamlit/secrets.toml 또는 환경 변수에 넣으세요.
  TOSS_CLIENT_ID = "..."
  TOSS_CLIENT_SECRET = "..."
"""
import json
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE = "https://openapi.tossinvest.com"


class TossError(Exception):
    pass


class TossReadOnly:
    def __init__(self, client_id, client_secret, timeout=20):
        if not client_id or not client_secret:
            raise TossError("TOSS_CLIENT_ID / TOSS_CLIENT_SECRET 이 설정되지 않았어요.")
        self._cid, self._secret, self._timeout = client_id, client_secret, timeout
        self._token, self._exp = None, 0.0
        self._last_call = {}

    # ---- 내부 ---------------------------------------------------------------
    def _request(self, method, path, params=None, data=None, headers=None):
        if method != "GET" and path != "/oauth2/token":
            raise TossError("조회 전용 클라이언트라 GET 이외의 요청은 보내지 않아요.")
        url = BASE + path + ("?" + urlencode(params) if params else "")
        req = Request(url, data=data, method=method,
                      headers={"Accept": "application/json", "User-Agent": "ai-stock-predictor", **(headers or {})})
        for attempt in range(4):
            try:
                with urlopen(req, timeout=self._timeout) as r:
                    return json.loads(r.read() or b"{}")
            except HTTPError as e:
                body = e.read().decode("utf-8", "ignore")
                if e.code == 429 and attempt < 3:
                    time.sleep(float(e.headers.get("Retry-After") or 1) + 0.3 * attempt)
                    continue
                try:
                    err = json.loads(body).get("error") or json.loads(body)
                except Exception:
                    err = {"message": body[:200]}
                code = err.get("code") or err.get("error") or e.code
                hint = {"ip-not-allowed": " → 토스증권 설정의 '허용 IP 관리'에 이 컴퓨터의 공인 IP를 등록하세요.",
                        "access_denied": " → 허용 IP 등록 또는 client_id/secret을 확인하세요.",
                        "invalid-token": " → 키를 다시 확인하세요."}.get(str(code), "")
                raise TossError(f"토스증권 API 오류 {e.code} ({code}): {err.get('message') or err.get('error_description') or ''}{hint}")
        raise TossError("요청이 너무 많아요. 잠시 뒤 다시 시도하세요.")

    def _throttle(self, group, per_sec):
        gap = 1.0 / per_sec
        wait = self._last_call.get(group, 0) + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        self._last_call[group] = time.time()

    def _auth(self):
        if self._token and time.time() < self._exp - 60:
            return self._token
        body = urlencode({"grant_type": "client_credentials", "client_id": self._cid,
                          "client_secret": self._secret}).encode()
        js = self._request("POST", "/oauth2/token", data=body,
                           headers={"Content-Type": "application/x-www-form-urlencoded"})
        if "access_token" not in js:
            raise TossError(f"토큰 발급 실패: {js.get('error_description') or js.get('error') or js}")
        self._token = js["access_token"]
        self._exp = time.time() + float(js.get("expires_in") or 600)
        return self._token

    def _get(self, path, params=None, account=None, group="STOCK", per_sec=4):
        self._throttle(group, per_sec)
        h = {"Authorization": f"Bearer {self._auth()}"}
        if account is not None:
            h["X-Tossinvest-Account"] = str(account)
        js = self._request("GET", path, params=params, headers=h)
        return js.get("result", js)

    # ---- 조회 API -------------------------------------------------------------
    def accounts(self):
        r = self._get("/api/v1/accounts", group="ACCOUNT", per_sec=0.9)
        if isinstance(r, dict):
            r = r.get("accounts") or r.get("items") or [r]
        return r

    def holdings(self, account_seq):
        return self._get("/api/v1/holdings", account=account_seq, group="ASSET", per_sec=4)

    def stocks(self, symbols):
        out = []
        for i in range(0, len(symbols), 200):
            r = self._get("/api/v1/stocks", {"symbols": ",".join(symbols[i:i + 200])}, group="STOCK", per_sec=4)
            out += r if isinstance(r, list) else (r.get("stocks") or r.get("items") or [])
        return out

    def list_stocks(self, market, security_type=None):
        p = {"market": market}
        if security_type:
            p["securityType"] = security_type
        r = self._get("/api/v1/stocks/all", p, group="STOCK_ALL", per_sec=0.9)
        return r if isinstance(r, list) else (r.get("stocks") or r.get("items") or [])

    def prices(self, symbols):
        out = []
        for i in range(0, len(symbols), 200):
            r = self._get("/api/v1/prices", {"symbols": ",".join(symbols[i:i + 200])}, group="MARKET_DATA", per_sec=10)
            out += r if isinstance(r, list) else (r.get("prices") or r.get("items") or [])
        return out


# --------------------------------------------------------------------------
# 도움 함수
# --------------------------------------------------------------------------
def num(x, prefer="krw"):
    """토스 응답의 숫자(문자열) 또는 금액 객체 {krw, usd} → float"""
    if x is None:
        return float("nan")
    if isinstance(x, dict):
        v = x.get(prefer)
        if v is None:
            v = next((v for v in x.values() if v is not None), None)
        return num(v)
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def to_yahoo(symbol, market_country, market=None):
    """토스 종목코드 → Yahoo Finance 코드 (005930 → 005930.KS, BRK.B → BRK-B)"""
    if market_country == "KR" or (symbol.isdigit() and len(symbol) == 6):
        return symbol + (".KQ" if market == "KOSDAQ" else ".KS")
    return symbol.replace(".", "-")
