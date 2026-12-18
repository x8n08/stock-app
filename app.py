import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="주식 상승·하락 분석기", layout="wide")
st.title("주식 상승·하락 분석기")
st.caption("코스피: 코드.KS (예: 005930.KS) | 코스닥: 코드.KQ (예: 086520.KQ) | 미국: 티커 그대로 (예: NVDA, AAPL)")

@st.cache_data(ttl=600)
def load_stock_data(ticker: str):
    return yf.Ticker(ticker).history(period="3y")

col_in1, col_in2 = st.columns([2, 1])
with col_in1:
    ticker = st.text_input("종목 코드 입력", value="005930.KS").strip().upper()
with col_in2:
    predict_days = st.selectbox("예측 기준 기간", [3, 5, 10, 20], index=1, format_func=lambda x: f"{x}거래일 뒤")

if ticker:
    with st.spinner("주가 데이터를 불러오고 AI가 분석 중입니다..."):
        df = load_stock_data(ticker)

    if df.empty or len(df) < 120:
        st.error("데이터를 불러오지 못했습니다. 종목 코드를 다시 확인해 주세요.")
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
            "RSI", "MACD_Hist", "Vol_Ratio"
        ]

        valid_df = df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=feature_cols + ["MA5", "MA20", "MA60", "Vol_MA5", "Vol_MA20"]
        ).copy()

        if len(valid_df) < 60:
            st.error("분석에 필요한 유효 거래일 데이터가 부족합니다.")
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
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("최근 종가", f"{latest['Close']:,.2f}", f"{change_pct:+.2f}%")
            m2.metric("지표 종합 점수", f"{score} / 100점")
            m3.metric(f"AI 상승 확률 ({predict_days}일 뒤)", f"{up_prob:.1f}%")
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
                low=chart_df["Low"], close=chart_df["Close"], name="주가"
            ))
            fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["MA20"], name="20일선", line=dict(color="orange")))
            fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["MA60"], name="60일선", line=dict(color="blue")))
            fig.update_layout(
                title=f"{ticker} 최근 6개월 주가 및 이동평균선",
                xaxis_rangeslider_visible=False,
                height=460,
                margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig, use_container_width=True)
