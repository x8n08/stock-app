import json
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="주식 상승·하락 분석기", layout="wide")
st.title("주식 상승·하락 분석기")

# 무료 등급에서 사용 가능한 Gemini 모델 (오류·한도 시 다음 모델 자동 전환)
FREE_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]

# 자주 찾는 국내·미국 종목 기본 사전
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

KR_RANK_LIST = [
    ("삼성전자", "005930.KS", "코스피"),
    ("SK하이닉스", "000660.KS", "코스피"),
    ("현대차", "005380.KS", "코스피"),
    ("기아", "000270.KS", "코스피"),
    ("NAVER", "035420.KS", "코스피"),
    ("카카오", "035720.KS", "코스피"),
    ("LG에너지솔루션", "373220.KS", "코스피"),
    ("삼성바이오로직스", "207940.KS", "코스피"),
    ("셀트리온", "068270.KS", "코스피"),
    ("KB금융", "105560.KS", "코스피"),
    ("한화에어로스페이스", "012450.KS", "코스피"),
    ("두산에너빌리티", "034020.KS", "코스피"),
    ("HD현대중공업", "329180.KS", "코스피"),
    ("한미반도체", "042700.KS", "코스피"),
    ("에코프로", "086520.KQ", "코스닥"),
]

US_RANK_LIST = [
    ("엔비디아", "NVDA", "미국"),
    ("애플", "AAPL", "미국"),
    ("테슬라", "TSLA", "미국"),
    ("마이크로소프트", "MSFT", "미국"),
    ("구글", "GOOGL", "미국"),
    ("아마존", "AMZN", "미국"),
    ("메타", "META", "미국"),
    ("넷플릭스", "NFLX", "미국"),
    ("팔란티어", "PLTR", "미국"),
    ("AMD", "AMD", "미국"),
    ("브로드컴", "AVGO", "미국"),
    ("마이크론", "MU", "미국"),
    ("TSMC", "TSM", "미국"),
    ("퀄컴", "QCOM", "미국"),
    ("일라이릴리", "LLY", "미국"),
]

PERIOD_OPTIONS = {
    "3일 뒤": 3,
    "1주일 뒤": 5,
    "2주일 뒤": 10,
    "1달 뒤": 20,
}


def get_gemini_api_key() -> str:
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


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

    for name, ticker, market in POPULAR_STOCKS:
        if q_norm == name.replace(" ", "").lower() or q_norm == ticker.lower():
            add_item(name, ticker, market)

    try:
        url = (
            "https://ac.stock.naver.com/ac?q="
            + urllib.parse.quote(q)
            + "&target=stock"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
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

    for name, ticker, market in POPULAR_STOCKS:
        if q_norm in name.replace(" ", "").lower() or q_norm in ticker.lower():
            add_item(name, ticker, market)

    if re.fullmatch(r"[A-Za-z0-9\.\-\^]+", q):
        if re.fullmatch(r"\d{6}", q):
            add_item(q, f"{q}.KS", "코스피")
            add_item(q, f"{q}.KQ", "코스닥")
        else:
            add_item(q.upper(), q.upper(), "직접 입력")

    return results[:12]


@st.cache_data(ttl=900)
def load_stock_data(ticker: str):
    try:
        return yf.Ticker(ticker).history(period="3y")
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600)
def load_upcoming_events(ticker: str):
    """야후 파이낸스에서 다음 실적 발표일·배당락일 조회"""
    events = []
    today = pd.Timestamp.today().normalize()
    try:
        cal = yf.Ticker(ticker).calendar
        cal_dict = {}
        if isinstance(cal, dict):
            cal_dict = cal
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            for idx in cal.index:
                cal_dict[str(idx)] = list(cal.loc[idx].values)

        def parse_dates(val):
            out = []
            items = val if isinstance(val, (list, tuple)) else [val]
            for v in items:
                if v is None:
                    continue
                try:
                    dt = pd.Timestamp(v)
                    if dt.tzinfo is not None:
                        dt = dt.tz_localize(None)
                    out.append(dt.normalize())
                except Exception:
                    pass
            return out

        for key, label in [
            ("Earnings Date", "실적 발표 예정"),
            ("Ex-Dividend Date", "배당락일"),
        ]:
            if key in cal_dict:
                for dt in parse_dates(cal_dict[key]):
                    days_left = (dt - today).days
                    if -2 <= days_left <= 60:
                        events.append({
                            "label": label,
                            "date": dt.strftime("%Y-%m-%d"),
                            "days_left": int(days_left),
                        })
    except Exception:
        pass
    return events


@st.cache_data(ttl=1800)
def fetch_stock_news(stock_name: str, ticker: str, limit: int = 12):
    """구글 뉴스 RSS에서 최신 종목·실적·이슈 기사 수집"""
    articles = []
    seen_titles = set()

    queries = [f"{stock_name} 주가 OR 실적 OR 어닝"]
    if not (ticker.endswith(".KS") or ticker.endswith(".KQ")):
        queries.append(f"{ticker} stock earnings OR news")

    for q in queries:
        try:
            url = (
                "https://news.google.com/rss/search?q="
                + urllib.parse.quote(q)
                + "&hl=ko&gl=KR&ceid=KR:ko"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                xml_data = resp.read()

            root = ET.fromstring(xml_data)
            for item in root.findall(".//item"):
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub_date = (item.findtext("pubDate") or "").strip()
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)
                articles.append({
                    "title": title,
                    "link": link,
                    "pub_date": pub_date[:16],
                })
                if len(articles) >= limit:
                    return articles
        except Exception:
            continue

    return articles


def analyze_news_with_gemini(
    api_key: str,
    stock_name: str,
    ticker: str,
    period_label: str,
    events: list,
    articles: list,
):
    """무료 등급 Gemini REST API로 최신 뉴스·어닝 이슈 종합 분석"""
    event_lines = (
        "\n".join([f"- {e['label']}: {e['date']} (D{e['days_left']:+d})" for e in events])
        if events
        else "- 등록된 공식 일정 없음"
    )
    news_lines = (
        "\n".join([f"- [{a['pub_date']}] {a['title']}" for a in articles])
        if articles
        else "- 수집된 최신 뉴스 없음"
    )

    prompt = f"""
당신은 객관적이고 신중한 주식 이슈 분석가입니다.
아래는 '{stock_name} ({ticker})'의 예정 일정과 최신 뉴스 헤드라인입니다.
예측 기간 '{period_label}' 관점에서 주가에 영향을 줄 호재·악재와 예정된 이슈(실적 발표, 어닝콜, 신제품, 수주, 금리·관세·규제 등)를 분석해 주세요.

[예정 일정]
{event_lines}

[최신 뉴스 헤드라인]
{news_lines}

반드시 아래 JSON 형식만 출력하세요(다른 설명 문구 금지):
{{
  "sentiment_score": -100에서 100 사이의 정수 (강한 악재 -100, 중립 0, 강한 호재 +100),
  "impact_label": "호재 우세" 또는 "중립" 또는 "악재 주의",
  "volatility_risk": "높음" 또는 "보통" 또는 "낮음",
  "upcoming_issues": ["뉴스/일정에서 파악된 예정 이슈 최대 3개 (없으면 빈 리스트)"],
  "summary": ["핵심 요약 1", "핵심 요약 2", "핵심 요약 3"],
  "caution": "차트와 이슈를 함께 볼 때 주의할 점 한 문장"
}}
""".strip()

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    body = json.dumps(payload).encode("utf-8")

    last_error = "AI 호출에 실패했습니다."
    for model_id in FREE_GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                resp_json = json.loads(resp.read().decode("utf-8"))

            text = (
                resp_json.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            if not text:
                continue

            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                m = re.search(r"\{.*\}", text, re.DOTALL)
                if not m:
                    continue
                parsed = json.loads(m.group(0))

            parsed["model_used"] = model_id
            parsed["sentiment_score"] = int(
                np.clip(int(parsed.get("sentiment_score", 0)), -100, 100)
            )
            return parsed, None

        except urllib.error.HTTPError as e:
            if e.code == 429:
                last_error = "무료 API 분당/일일 한도에 잠시 도달했습니다. 1분 뒤 다시 시도해 주세요."
                continue
            elif e.code in (400, 401, 403):
                return None, "API 키가 올바르지 않거나 권한이 없습니다. Streamlit Secrets의 GEMINI_API_KEY를 확인해 주세요."
            else:
                last_error = f"API 오류 (HTTP {e.code})"
                continue
        except Exception as e:
            last_error = f"네트워크 오류: {e}"
            continue

    return None, last_error


def format_price(price: float, ticker: str) -> str:
    if ticker.endswith(".KS") or ticker.endswith(".KQ"):
        return f"{price:,.0f}원"
    return f"${price:,.2f}"


def build_forecast_path(
    last_date,
    last_close: float,
    predict_days: int,
    expected_ret: float,
    daily_vol: float,
    event_vol_boost: float = 1.0,
):
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=predict_days)
    forecast_dates = [last_date] + list(future_dates)
    forecast_mid = [last_close]
    forecast_upper = [last_close]
    forecast_lower = [last_close]

    adj_vol = daily_vol * event_vol_boost
    for step in range(1, predict_days + 1):
        progress = step / predict_days
        mid_price = last_close * ((1.0 + expected_ret) ** progress)
        band_ratio = adj_vol * np.sqrt(step)
        upper_price = mid_price * (1.0 + band_ratio)
        lower_price = max(mid_price * (1.0 - band_ratio), last_close * 0.1)

        forecast_mid.append(float(mid_price))
        forecast_upper.append(float(upper_price))
        forecast_lower.append(float(lower_price))

    return forecast_dates, forecast_mid, forecast_upper, forecast_lower


def analyze_stock(raw_df: pd.DataFrame, predict_days: int):
    if raw_df is None or raw_df.empty or len(raw_df) < 120:
        return None

    df = raw_df.copy()
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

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
        return None

    latest = valid_df.iloc[-1]
    prev = valid_df.iloc[-2]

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

    if score >= 70:
        signal_text = "상승 우세"
    elif score >= 45:
        signal_text = "관망(중립)"
    else:
        signal_text = "하락 주의"

    model_df = valid_df.copy()
    model_df["Future_Close"] = model_df["Close"].shift(-predict_days)
    model_df = model_df.dropna(subset=["Future_Close"]).copy()
    model_df["Future_Ret"] = (model_df["Future_Close"] / model_df["Close"]) - 1.0
    model_df["Target"] = (model_df["Future_Close"] > model_df["Close"]).astype(int)

    if len(model_df) < 40:
        return None

    X = model_df[feature_cols]
    y = model_df["Target"]

    split_idx = int(len(model_df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    if len(np.unique(y_train)) < 2 or len(np.unique(y)) < 2:
        return None

    test_model = RandomForestClassifier(n_estimators=150, max_depth=5, random_state=42)
    test_model.fit(X_train, y_train)
    past_acc = accuracy_score(y_test, test_model.predict(X_test)) * 100

    final_model = RandomForestClassifier(n_estimators=150, max_depth=5, random_state=42)
    final_model.fit(X, y)

    probs = final_model.predict_proba(valid_df[feature_cols].iloc[-1:])[0]
    classes = list(final_model.classes_)
    up_prob = (probs[classes.index(1)] * 100) if 1 in classes else 0.0

    up_rets = model_df.loc[model_df["Target"] == 1, "Future_Ret"]
    down_rets = model_df.loc[model_df["Target"] == 0, "Future_Ret"]
    avg_up = float(up_rets.median()) if len(up_rets) > 0 and pd.notna(up_rets.median()) else 0.02
    avg_down = float(down_rets.median()) if len(down_rets) > 0 and pd.notna(down_rets.median()) else -0.02

    p = up_prob / 100.0
    expected_ret = float(np.clip(p * avg_up + (1.0 - p) * avg_down, -0.35, 0.35))

    raw_vol = valid_df["Ret_1d"].tail(60).std()
    daily_vol = float(np.clip(raw_vol if pd.notna(raw_vol) and raw_vol > 0 else 0.02, 0.005, 0.08))

    last_date = valid_df.index[-1]
    last_close = float(latest["Close"])

    change_pct = ((latest["Close"] - prev["Close"]) / prev["Close"]) * 100
    combo_score = round(score * 0.5 + up_prob * 0.5, 1)

    return {
        "close": last_close,
        "change_pct": float(change_pct),
        "score": int(score),
        "signal_text": signal_text,
        "reasons": reasons,
        "up_prob": float(up_prob),
        "past_acc": float(past_acc),
        "combo_score": float(combo_score),
        "expected_ret": expected_ret,
        "daily_vol": daily_vol,
        "last_date": last_date,
        "valid_df": valid_df,
    }


# ==========================================
# 상단 페이지(탭) 분리
# ==========================================
tab1, tab2 = st.tabs(["개별 종목 분석", "상승 확률 순위표"])

# ------------------------------------------
# 탭 1: 개별 종목 분석
# ------------------------------------------
with tab1:
    st.caption("한글 종목명(예: 삼성전자, 엔비디아, 테슬라) 또는 영문 티커(예: NVDA, AAPL)로 검색하세요.")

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
            key="single_period",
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

        with st.spinner(f"{stock_name} 데이터를 불러오고 분석 중입니다..."):
            raw_df = load_stock_data(ticker)
            res = analyze_stock(raw_df, predict_days)
            events = load_upcoming_events(ticker)
            articles = fetch_stock_news(stock_name, ticker)

        if res is None:
            st.error(f"{stock_name}({ticker})의 주가 데이터를 분석하지 못했습니다. 다른 종목을 선택해 주세요.")
        else:
            st.subheader(f"{stock_name} ({ticker})")

            # 예측 기간 내 예정 이벤트 확인
            calendar_window = int(predict_days * 1.6) + 2
            near_events = [e for e in events if 0 <= e["days_left"] <= calendar_window]
            if near_events:
                ev_text = " / ".join(
                    [f"{e['label']} ({e['date']}, D-{e['days_left']})" for e in near_events]
                )
                st.warning(f"예측 기간 내 주요 일정 감지: {ev_text} — 발표 전후 변동성이 커질 수 있습니다.")

            # Gemini AI 뉴스·이슈 분석 상태 확인
            ai_state_key = f"gemini_news_{ticker}_{period_label}"
            api_key = get_gemini_api_key()

            if api_key:
                if st.button(
                    f"AI로 최신 뉴스·어닝 이슈까지 반영해 예측하기 ({period_label})",
                    type="primary",
                    use_container_width=True,
                ):
                    with st.spinner("Gemini 무료 AI가 최신 뉴스와 예정 이슈를 읽고 있습니다..."):
                        ai_result, ai_err = analyze_news_with_gemini(
                            api_key, stock_name, ticker, period_label, events, articles
                        )
                    if ai_err:
                        st.error(ai_err)
                    else:
                        st.session_state[ai_state_key] = ai_result
            else:
                st.info(
                    "Streamlit Cloud의 Manage app → Settings → Secrets에 `GEMINI_API_KEY`를 넣으면 "
                    "AI 뉴스·어닝 이슈 분석 버튼이 활성화됩니다."
                )

            ai_news = st.session_state.get(ai_state_key)

            # 뉴스·일정 반영 보정 계산
            event_vol_boost = 1.25 if near_events else 1.0
            final_up_prob = res["up_prob"]
            final_expected_ret = res["expected_ret"]

            if ai_news:
                sent = ai_news["sentiment_score"]  # -100 ~ +100
                news_prob = (sent + 100) / 2.0
                final_up_prob = float(np.clip(res["up_prob"] * 0.8 + news_prob * 0.2, 5.0, 95.0))
                news_ret_adj = (sent / 100.0) * 0.03 * np.sqrt(predict_days / 5.0)
                final_expected_ret = float(np.clip(res["expected_ret"] + news_ret_adj, -0.35, 0.35))
                if ai_news.get("volatility_risk") == "높음":
                    event_vol_boost = max(event_vol_boost, 1.3)

            forecast_dates, forecast_mid, forecast_upper, forecast_lower = build_forecast_path(
                res["last_date"],
                res["close"],
                predict_days,
                final_expected_ret,
                res["daily_vol"],
                event_vol_boost,
            )

            # 핵심 지표 카드
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("최근 종가", format_price(res["close"], ticker), f"{res['change_pct']:+.2f}%")
            m2.metric("지표 종합 점수", f"{res['score']} / 100점")
            prob_title = f"종합 상승 확률 ({period_label})" if ai_news else f"차트 AI 확률 ({period_label})"
            m3.metric(prob_title, f"{final_up_prob:.1f}%")
            m4.metric(
                f"예상 주가 ({period_label})",
                format_price(forecast_mid[-1], ticker),
                f"{final_expected_ret * 100:+.2f}%",
            )
            m5.metric("과거 차트 적중률", f"{res['past_acc']:.1f}%")

            if res["score"] >= 70:
                st.success("차트 판정: 상승 우세 구간입니다.")
            elif res["score"] >= 45:
                st.warning("차트 판정: 관망(중립) 구간입니다.")
            else:
                st.error("차트 판정: 하락 주의 구간입니다.")

            st.caption(
                f"{period_label} 예상 변동 범위: "
                f"{format_price(forecast_lower[-1], ticker)} ~ {format_price(forecast_upper[-1], ticker)} "
                + ("(차트 + AI 뉴스·이슈 반영)" if ai_news else "(과거 차트·변동성 기준)")
            )

            # Gemini 뉴스 분석 결과 박스
            if ai_news:
                with st.container(border=True):
                    st.markdown(
                        f"**AI 뉴스·이슈 분석 결과** "
                        f"(`{ai_news['impact_label']}` · 뉴스 점수 `{ai_news['sentiment_score']:+d}점` · "
                        f"변동성 위험 `{ai_news.get('volatility_risk', '보통')}`)"
                    )
                    if ai_news.get("upcoming_issues"):
                        st.markdown("**감지된 예정 이슈**")
                        for issue in ai_news["upcoming_issues"]:
                            st.write(f"- {issue}")
                    if ai_news.get("summary"):
                        st.markdown("**최신 뉴스 핵심 요약**")
                        for line in ai_news["summary"]:
                            st.write(f"- {line}")
                    if ai_news.get("caution"):
                        st.caption(f"주의 포인트: {ai_news['caution']} (모델: {ai_news.get('model_used', '')})")

            if res["past_acc"] < 55:
                st.info("참고: 이 종목은 과거 차트 적중률이 55% 미만이라 예상 그래프는 참고용으로만 보세요.")

            # 차트 + 미래 예상 그래프
            chart_df = res["valid_df"].tail(90)
            fig = go.Figure()

            fig.add_trace(go.Candlestick(
                x=chart_df.index, open=chart_df["Open"], high=chart_df["High"],
                low=chart_df["Low"], close=chart_df["Close"], name="실제 주가",
            ))
            fig.add_trace(go.Scatter(
                x=chart_df.index, y=chart_df["MA20"],
                name="20일선", line=dict(color="orange", width=1.5),
            ))
            fig.add_trace(go.Scatter(
                x=chart_df.index, y=chart_df["MA60"],
                name="60일선", line=dict(color="blue", width=1.5),
            ))
            fig.add_trace(go.Scatter(
                x=forecast_dates, y=forecast_upper,
                mode="lines", line=dict(width=0),
                name="예상 상단", showlegend=False, hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=forecast_dates, y=forecast_lower,
                mode="lines", line=dict(width=0),
                fill="tonexty", fillcolor="rgba(156, 39, 176, 0.16)",
                name="예상 변동 범위",
            ))
            fig.add_trace(go.Scatter(
                x=forecast_dates, y=forecast_mid,
                mode="lines+markers",
                line=dict(color="#9C27B0", width=3, dash="dot"),
                marker=dict(size=5),
                name=f"예상 경로 ({'이슈 반영' if ai_news else '차트 기준'})",
            ))

            fig.add_shape(
                type="line",
                x0=res["last_date"], x1=res["last_date"],
                y0=0, y1=1, yref="paper",
                line=dict(color="gray", width=1.5, dash="dash"),
            )
            fig.add_annotation(
                x=res["last_date"], y=1, yref="paper",
                text="오늘 (예측 시작)", showarrow=False,
                yshift=10, font=dict(color="gray", size=12),
            )

            fig.update_layout(
                title=f"{stock_name} 주가 및 {period_label} 예상 그래프",
                xaxis_rangeslider_visible=False,
                height=500,
                margin=dict(l=10, r=10, t=50, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig, use_container_width=True)

            # 세부 점수 & 최신 뉴스 원문 링크
            with st.expander("세부 차트 점수 근거 보기", expanded=False):
                for r in res["reasons"]:
                    st.write(f"- {r}")

            with st.expander(f"수집된 최신 뉴스 목록 ({len(articles)}건)", expanded=False):
                if not articles:
                    st.write("수집된 최신 뉴스가 없습니다.")
                else:
                    for a in articles:
                        st.markdown(f"- [{a['title']}]({a['link']}) ({a['pub_date']})")


# ------------------------------------------
# 탭 2: 상승 확률 순위표
# ------------------------------------------
with tab2:
    st.caption("주요 대표 종목과 내 관심 종목을 한 번에 분석해 상승 확률이 높은 순서대로 정리합니다.")

    rc1, rc2 = st.columns([2, 1])
    with rc1:
        market_group = st.selectbox(
            "스캔할 종목 묶음",
            ["국내 대표 15종목", "미국 대표 15종목", "국내 + 미국 전체 30종목"],
        )
    with rc2:
        rank_period_label = st.selectbox(
            "예측 기간",
            list(PERIOD_OPTIONS.keys()),
            index=1,
            key="rank_period",
        )
        rank_predict_days = PERIOD_OPTIONS[rank_period_label]

    custom_input = st.text_input(
        "같이 분석할 관심 종목 추가 (선택, 쉼표로 구분)",
        placeholder="예: 삼양식품, 액센츄어, 코카콜라",
    )

    if st.button("상승 확률 순위 스캔 시작", type="primary", use_container_width=True):
        if market_group == "국내 대표 15종목":
            targets = list(KR_RANK_LIST)
        elif market_group == "미국 대표 15종목":
            targets = list(US_RANK_LIST)
        else:
            targets = list(KR_RANK_LIST) + list(US_RANK_LIST)

        seen_tickers = {t[1].upper() for t in targets}
        if custom_input.strip():
            for word in [w.strip() for w in custom_input.split(",") if w.strip()]:
                found = search_stocks(word)
                if found:
                    top_match = found[0]
                    if top_match["ticker"].upper() not in seen_tickers:
                        targets.append((top_match["name"], top_match["ticker"], top_match["market"]))
                        seen_tickers.add(top_match["ticker"].upper())

        progress_bar = st.progress(0)
        status_text = st.empty()
        rows = []

        for idx, (name, ticker, market) in enumerate(targets):
            status_text.text(f"분석 중 ({idx + 1}/{len(targets)}): {name} ({ticker})...")
            raw_df = load_stock_data(ticker)
            res = analyze_stock(raw_df, rank_predict_days)
            if res is not None:
                rows.append({
                    "종목명": name,
                    "코드": ticker,
                    "시장": market,
                    "최근 종가": format_price(res["close"], ticker),
                    "등락률(%)": round(res["change_pct"], 2),
                    "AI 상승 확률(%)": round(res["up_prob"], 1),
                    "예상 변화(%)": round(res["expected_ret"] * 100, 2),
                    "지표 점수": res["score"],
                    "종합 점수": res["combo_score"],
                    "과거 적중률(%)": round(res["past_acc"], 1),
                    "판정": res["signal_text"],
                })
            progress_bar.progress((idx + 1) / len(targets))

        status_text.empty()
        progress_bar.empty()

        st.session_state["rank_rows"] = rows
        st.session_state["rank_meta"] = f"{market_group} · {rank_period_label} 기준"

    if "rank_rows" in st.session_state:
        rows = st.session_state["rank_rows"]
        if not rows:
            st.error("분석된 종목이 없습니다. 잠시 후 다시 시도해 주세요.")
        else:
            st.subheader(f"스캔 결과 ({st.session_state.get('rank_meta', '')})")

            f1, f2 = st.columns([2, 1])
            with f1:
                sort_by = st.selectbox(
                    "정렬 기준",
                    ["AI 상승 확률(%)", "종합 점수", "지표 점수", "예상 변화(%)"],
                    index=0,
                )
            with f2:
                st.write("")
                only_reliable = st.checkbox("과거 적중률 55% 이상만 보기", value=False)

            rank_df = pd.DataFrame(rows)
            if only_reliable:
                rank_df = rank_df[rank_df["과거 적중률(%)"] >= 55.0].copy()

            if rank_df.empty:
                st.warning("과거 적중률 55% 이상 조건에 맞는 종목이 없습니다. 체크를 해제해 전체 순위를 확인해 보세요.")
            else:
                rank_df = rank_df.sort_values(
                    by=[sort_by, "지표 점수"], ascending=False
                ).reset_index(drop=True)
                rank_df.index = rank_df.index + 1
                rank_df.index.name = "순위"

                top_n = min(3, len(rank_df))
                top_cols = st.columns(top_n)
                for i in range(top_n):
                    row = rank_df.iloc[i]
                    top_cols[i].metric(
                        f"{i + 1}위 · {row['종목명']} ({row['시장']})",
                        f"AI {row['AI 상승 확률(%)']:.1f}%",
                        f"예상 {row['예상 변화(%)']:+.2f}% · 지표 {row['지표 점수']}점",
                    )

                st.dataframe(
                    rank_df,
                    use_container_width=True,
                    column_config={
                        "AI 상승 확률(%)": st.column_config.ProgressColumn(
                            "AI 상승 확률",
                            min_value=0,
                            max_value=100,
                            format="%.1f%%",
                        ),
                        "예상 변화(%)": st.column_config.NumberColumn(
                            "예상 변화",
                            format="%+.2f%%",
                        ),
                        "지표 점수": st.column_config.NumberColumn(
                            "지표 점수",
                            format="%d점",
                        ),
                        "등락률(%)": st.column_config.NumberColumn(
                            "등락률",
                            format="%+.2f%%",
                        ),
                        "과거 적중률(%)": st.column_config.NumberColumn(
                            "과거 적중률",
                            format="%.1f%%",
                        ),
                    },
                )
                st.caption("참고: 순위표는 무료 API 호출 한도를 아끼기 위해 차트·AI 패턴으로 빠르게 스캔합니다. 관심 가는 종목은 '개별 종목 분석' 탭에서 뉴스·어닝 이슈까지 함께 확인하세요.")
