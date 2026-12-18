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
