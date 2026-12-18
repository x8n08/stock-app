import json
import re
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="주식 상승·하락 분석기", layout="wide")
st.title("주식 상승·하락 분석기")
st.caption("한글 종목명(예: 삼성전자, 엔비디아, 테슬라) 또는 영문 티커(예: NVDA, AAPL)로 검색하세요.")

# 자주 찾는 국내·미국 종목 기본 사전 (네트워크 검색이 지연될 때도 바로 동작)
POPULAR_STOCKS = [
    ("삼성전자", "005930.KS", "코스피"),
    ("SK하이닉스", "000660.KS", "코스피"),
    ("현대차", "005380.KS", "코스피"),
    ("기아", "000270.KS", "코스피"),
    ("네이버", "035420.KS", "코스피"),
    ("NAVER", "035420.KS", "코스피"),
    ("카카오", "035720.KS", "코스피"),
    ("LG에너지솔루션", "373220.KS", "코스피"),
    ("삼성바이오로직스", "207940.KS", "코스피"),
    ("셀트리온", "068270.KS", "코스피"),
    ("삼성SDI", "006400.KS", "코스피"),
    ("POSCO홀딩스", "005490.KS", "코스피"),
    ("KB금융", "105560.KS", "코스피"),
    ("신한지주", "055550.KS", "코스피"),
    ("한화에어로스페이스", "012450.KS", "코스피"),
    ("두산에너빌리티", "034020.KS", "코스피"),
    ("HD현대중공업", "329180.KS", "코스피"),
    ("LG전자", "066570.KS", "코스피"),
    ("삼성물산", "028260.KS", "코스피"),
    ("하이브", "352820.KS", "코스피"),
    ("크래프톤", "259960.KS", "코스피"),
    ("삼양식품", "003230.KS", "코스피"),
    ("한미반도체", "042700.KS", "코스피"),
    ("에코프로", "086520.KQ", "코스닥"),
    ("에코프로비엠", "247540.KQ", "코스닥"),
    ("알테오젠", "196170.KQ", "코스닥"),
    ("엔비디아", "NVDA", "미국"),
    ("애플", "AAPL", "미국"),
    ("테슬라", "TSLA", "미국"),
    ("마이크로소프트", "MSFT", "미국"),
    ("구글", "GOOGL", "미국"),
    ("알파벳", "GOOGL", "미국"),
    ("아마존", "AMZN", "미국"),
    ("메타", "META", "미국"),
    ("넷플릭스", "NFLX", "미국"),
    ("팔란티어", "PLTR", "미국"),
    ("AMD", "AMD", "미국"),
    ("인텔", "INTC", "미국"),
    ("브로드컴", "AVGO", "미국"),
    ("마이크론", "MU", "미국"),
    ("TSMC", "TSM", "미국"),
    ("퀄컴", "QCOM", "미국"),
    ("액센츄어", "ACN", "미국"),
    ("코카콜라", "KO", "미국"),
    ("스타벅스", "SBUX", "미국"),
    ("일라이릴리", "LLY", "미국"),
    ("아이온큐", "IONQ", "미국"),
    ("S&P500", "SPY", "미국 ETF"),
    ("나스닥100", "QQQ", "미국 ETF"),
]

PERIOD_OPTIONS = {
    "3일 뒤": 3,
    "1주일 뒤": 5,
    "2주일 뒤": 10,
    "1달 뒤": 20,
}


@st.cache_data(ttl=3600)
def search_stocks(query: str):
    q = query.strip()
    if not q:
        return []

    q_norm = q.replace(" ", "").lower()
    results = []
    seen = set()

    def add_item(name: str, ticker: str, market: str):
        key = ticker.upper()
        if key not in seen:
            seen.add(key)
            results.append({"name": name, "ticker": key, "market": market})

    # 1) 기본 사전에서 완전 일치 우선 검색
    for name, ticker, market in POPULAR_STOCKS:
        if q_norm == name.replace(" ", "").lower() or q_norm == ticker.lower():
            add_item(name, ticker, market)

    # 2) 네이버 증권 자동완성으로 국내·미국 전체 종목 실시간 검색
    try:
        url = (
            "https://ac.stock.naver.com/ac?q="
            + urllib.parse.quote(q)
            + "&target=stock"
        )
        req = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        for item in data.get("items", []):
            code = str(item.get("code", "")).strip()
            name = str(item.get("name", "")).strip()
            nation = str(item.get("nationCode", "")).upper()
            type_code = str(item.get("typeCode", "")).upper()
            type_name = str(item.get("typeName", "")).strip()

            if not code or not name:
                continue

            if nation == "KOR":
                if "KOSDAQ" in type_code or "코스닥" in type_name:
                    yf_ticker = f"{code}.KQ"
                    market = "코스닥"
                else:
                    yf_ticker = f"{code}.KS"
                    market = "코스피"
                add_item(name, yf_ticker, market)
            elif nation == "USA":
                yf_ticker = code.replace("/", "-").replace(".", "-")
                market = type_name if type_name else "미국"
                add_item(name, yf_ticker, market)
    except Exception:
        pass

    # 3) 기본 사전 부분 일치 보완
    for name, ticker, market in POPULAR_STOCKS:
        if q_norm in name.replace(" ", "").lower() or q_norm in ticker.lower():
            add_item(name, ticker, market)

    # 4) 영문 티커 또는 .KS/.KQ 코드를 직접 입력한 경우 그대로 허용
    if re.fullmatch(r"[A-Za-z0-9\.\-\^]+", q):
        if re.fullmatch(r"\d{6}", q):
            add_item(q, f"{q}.KS", "코스피")
            add_item(q, f"{q}.KQ", "코스닥")
        else:
            add_item(q.upper(), q.upper(), "직접 입력")

    return results[:12]


@st.cache_data(ttl=600)
def load_stock_data(ticker: str):
    return yf.Ticker(ticker).history(period="3y")


def format_price(price: float, ticker: str) -> str:
    if ticker.endswith(".KS") or ticker.endswith(".KQ"):
        return f"{price:,.0f}원"
    return f"${price:,.2f}"


col_in1, col_in2 = st.columns([2, 1])
with col_in1:
    query = st.text_input(
        "종목 검색",
        value="삼성전자",
        placeholder="예: 삼성전자, SK하이닉스, 엔비디아, 테슬라",
    )
with col_in2:
    period_label = st.selectbox(
        "예측 기간",
        list(PERIOD_OPTIONS.keys()),
        index=1,
    )
    predict_days = PERIOD_OPTIONS[period_label]

selected_stock = None
if query.strip():
    matches = search_stocks(query)
    if not matches:
        st.warning("검색된 종목이 없습니다. 정확한 한글 종목명이나 영문 티커를 입력해 주세요.")
    elif len(matches) == 1:
        selected_stock = matches[0]
    else:
        labels = [
            f"{m['name']} ({m['ticker']} · {m['market']})" for m in matches
        ]
        chosen_idx = st.selectbox(
            "검색 결과 선택",
            range(len(matches)),
            format_func=lambda i: labels[i],
        )
        selected_stock = matches[chosen_idx]

if selected_stock:
    ticker = selected_stock["ticker"]
    stock_name = selected_stock["name"]

    with st.spinner(f"{stock_name} 데이터를 불러오고 AI가 분석 중입니다..."):
        df = load_stock_data(ticker)

    if df.empty or len(df) < 120:
        st.error(f"{stock_name}({ticker})의 주가 데이터를 불러오지 못했습니다. 다른 종목을 선택해 주세요.")
    else:
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        # 기술적 지표 계산
        df["MA5"] = df["Close"].rolling(5).mean()
        df["MA20"] = df["Close"].rolling(20).mean()
        df["MA60"] = df["Close"].rolling(60).mean()

        delta = df["Close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        df["RSI"] = (100 - (100 / (1 + rs))).fillna(50)

        ema12 = df["Close"].ewm(span=12, adjust=False).mean()
        ema26 = df["Close"].ewm(span=26, adjust=False).mean()
        df["MACD"] = ema12 - ema26
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

        df["Vol_MA5"] = df["Volume"].rolling(5).mean()
        df["Vol_MA20"] = df["Volume"].rolling(20).mean()
        df["Vol_Ratio"] = (df["Volume"] / df["Vol_MA20"].replace(0, np.nan)).fillna(1.0)
        df["Ret_1d"] = df["Close"].pct_change(1)
        df["Ret_5d"] = df["Close"].pct_change(5)
        df["Ret_20d"] = df["Close"].pct_change(20)
        df["Disp_MA20"] = (df["Close"] - df["MA20"]) / df["MA20"]
        df["Disp_MA60"] = (df["Close"] - df["MA60"]) / df["MA60"]

        feature_cols = [
            "Ret_1d", "Ret_5d", "Ret_20d",
            "Disp_MA20", "Disp_MA60",
            "RSI", "MACD_Hist", "Vol_Ratio",
        ]

        valid_df = df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=feature_cols + ["MA5", "MA20", "MA60", "Vol_MA5", "Vol_MA20"]
        ).copy()

        if len(valid_df) < 60:
            st.error("분석에 필요한 최근 거래일 데이터가 부족합니다.")
        else:
            latest = valid_df.iloc[-1]
            prev = valid_df.iloc[-2]

            # 1. 지표 종합 점수 계산
            score = 0
            reasons = []

            if latest["Close"] > latest["MA20"]:
                score += 15
                reasons.append("20일선 위 위치 (+15)")
            else:
                reasons.append("20일선 아래 위치 (+0)")

            if latest["MA20"] > latest["MA60"]:
                score += 15
                reasons.append("20일선 > 60일선 정배열 (+15)")
            else:
                reasons.append("20일선 < 60일선 역배열 (+0)")

            if latest["Close"] > latest["MA5"]:
                score += 15
                reasons.append("단기 5일선 돌파 (+15)")
            else:
                reasons.append("단기 5일선 하회 (+0)")

            if latest["MACD"] > latest["MACD_Signal"]:
                score += 20
                reasons.append("MACD 상승 추세 (+20)")
            elif latest["MACD_Hist"] > prev["MACD_Hist"]:
                score += 10
                reasons.append("MACD 반등 조짐 (+10)")
            else:
                reasons.append("MACD 하락 추세 (+0)")

            rsi = latest["RSI"]
            if rsi < 30:
                score += 20
                reasons.append(f"RSI {rsi:.1f} 과매도 반등 기대 (+20)")
            elif rsi <= 65:
                score += 15
                reasons.append(f"RSI {rsi:.1f} 안정 구간 (+15)")
            elif rsi <= 70:
                score += 8
                reasons.append(f"RSI {rsi:.1f} 다소 과열 (+8)")
            else:
                reasons.append(f"RSI {rsi:.1f} 과매수 주의 (+0)")

            if latest["Vol_MA5"] > latest["Vol_MA20"] and latest["Ret_5d"] > 0:
                score += 15
                reasons.append("상승 중 거래량 증가 (+15)")
            elif latest["Vol_MA5"] > latest["Vol_MA20"] and latest["Ret_5d"] <= 0:
                reasons.append("하락 중 거래량 증가 주의 (+0)")
            else:
                score += 8
                reasons.append("거래량 보통 (+8)")

            # 2. 머신러닝 AI 예측
            model_df = valid_df.copy()
            model_df["Future_Close"] = model_df["Close"].shift(-predict_days)
            model_df = model_df.dropna(subset=["Future_Close"]).copy()
            model_df["Target"] = (model_df["Future_Close"] > model_df["Close"]).astype(int)

            X = model_df[feature_cols]
            y = model_df["Target"]

            split_idx = int(len(model_df) * 0.8)
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

            test_model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
            test_model.fit(X_train, y_train)
            past_acc = accuracy_score(y_test, test_model.predict(X_test)) * 100

            final_model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
            final_model.fit(X, y)

            probs = final_model.predict_proba(valid_df[feature_cols].iloc[-1:])[0]
            classes = list(final_model.classes_)
            up_prob = (probs[classes.index(1)] * 100) if 1 in classes else 0.0

            # 3. 요약 카드 표시
            change_pct = ((latest["Close"] - prev["Close"]) / prev["Close"]) * 100
            st.subheader(f"{stock_name} ({ticker})")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("최근 종가", format_price(latest["Close"], ticker), f"{change_pct:+.2f}%")
            m2.metric("지표 종합 점수", f"{score} / 100점")
            m3.metric(f"AI 상승 확률 ({period_label})", f"{up_prob:.1f}%")
            m4.metric("과거 테스트 적중률", f"{past_acc:.1f}%")

            if score >= 70:
                st.success("종합 판정: 상승 우세 구간입니다.")
            elif score >= 45:
                st.warning("종합 판정: 관망(중립) 구간입니다.")
            else:
                st.error("종합 판정: 하락 주의 구간입니다.")

            if past_acc < 55:
                st.info("참고: 이 종목은 과거 테스트 적중률이 55% 미만이라 AI 확률은 참고용으로만 보세요.")

            with st.expander("세부 점수 근거 보기", expanded=True):
                for r in reasons:
                    st.write(f"- {r}")

            # 4. 차트 표시
            chart_df = valid_df.tail(120)
            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=chart_df.index, open=chart_df["Open"], high=chart_df["High"],
                low=chart_df["Low"], close=chart_df["Close"], name="주가",
            ))
            fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["MA20"], name="20일선", line=dict(color="orange")))
            fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["MA60"], name="60일선", line=dict(color="blue")))
            fig.update_layout(
                title=f"{stock_name} 최근 6개월 주가 및 이동평균선",
                xaxis_rangeslider_visible=False,
                height=460,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
