# AI 주가 예측 웹 앱

브라우저에서 종목을 고르면 두 가지를 예측합니다.

- **몇 달 뒤 가격 (1·3·6·12개월)**: 예상 가격, 50%·80% 범위, 오를 확률, 과거 검증 성적
- **내일 오를지 내릴지**: 다음 거래일 상승 확률, 모의 투자 결과, 실적·연준·뉴스 정보

> 교육·연구용입니다. 투자 조언이 아니며, 주가는 누구도 정확히 예측할 수 없습니다.

## 1. 내 컴퓨터에서 실행하기

1. 파이썬 3.10 이상을 설치합니다 (https://www.python.org).
2. 이 폴더에서 터미널(명령 프롬프트)을 열고 아래를 실행합니다.

```
pip install -r requirements.txt
streamlit run app.py
```

3. 브라우저가 자동으로 열립니다. 열리지 않으면 http://localhost:8501 에 접속하세요.
4. 끝낼 때는 터미널에서 `Ctrl + C`를 누릅니다.

## 2. 인터넷에 올려서 링크로 쓰기 (무료)

Streamlit Community Cloud를 쓰면 휴대폰이나 다른 사람도 링크로 접속할 수 있어요.

1. GitHub(https://github.com)에 가입하고 새 저장소(repository)를 만듭니다.
2. 이 폴더의 파일 5개(`app.py`, `stock_predictor.py`, `stock_forecaster.py`,
   `requirements.txt`, `README.md`)를 저장소에 올립니다.
3. https://share.streamlit.io 에 GitHub 계정으로 로그인 → **Create app** →
   저장소와 `app.py`를 선택 → **Deploy**.
4. (선택) Alpha Vantage 키를 매번 입력하기 싫다면, 앱 설정의 **Secrets**에 아래처럼 넣습니다.
   ```
   ALPHAVANTAGE_API_KEY = "내_키"
   ```
   이렇게 하면 키가 화면이나 코드에 노출되지 않아요. 단, 링크를 아는 사람은 누구나
   내 키로 예측을 돌릴 수 있으니(무료 키는 하루 25회 제한) 공유할 때 주의하세요.

참고: Yahoo Finance가 클라우드 서버의 요청을 가끔 막을 때가 있습니다. 그럴 땐 잠시 뒤
다시 시도하거나 내 컴퓨터에서 실행하세요.

## 3. Alpha Vantage 키 (선택)

https://www.alphavantage.co/support/#api-key 에서 무료로 받을 수 있습니다.

- 몇 달 뒤 예측: PER, 매출·순이익 성장률, 이익률 추가
- 내일 예측: 뉴스 감성 점수 추가
- 미국 주식만 지원, 무료 키는 하루 25회 요청

## 4. 명령줄로도 그대로 쓸 수 있어요

```
python stock_forecaster.py NVDA --horizons 1,3,6
python stock_predictor.py AAPL --compare
```
