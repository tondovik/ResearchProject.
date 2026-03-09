import yfinance as yf
import pandas as pd
import pandas_ta as ta
from config import START_DATE

def build_dataset(ticker):

    df = yf.download(ticker, start=START_DATE)

    df["RSI"] = ta.rsi(df["Close"], length=14)

    macd = ta.macd(df["Close"])
    df["MACD"] = macd["MACD_12_26_9"]

    df["MA50"] = df["Close"].rolling(50).mean()
    df["MA200"] = df["Close"].rolling(200).mean()

    df = df.dropna()

    return df