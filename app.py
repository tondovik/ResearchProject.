import streamlit as st
from config import STOCKS
from features.dataset_builder import build_dataset
from features.sentiment import get_sentiment
from models.arima_model import arima_predict
from models.lstm_model import lstm_predict
from models.ensemble import combine

st.title("AI Stock Prediction Engine")

stock = st.selectbox("Select Stock", STOCKS)

if st.button("Predict Tomorrow"):

    df = build_dataset(stock)

    sentiment = get_sentiment(stock)

    arima = arima_predict(df["Close"])

    lstm = lstm_predict(df["Close"])

    prediction = combine(arima,lstm,sentiment)

    st.write("ARIMA:", arima)
    st.write("LSTM:", lstm)
    st.write("Sentiment:", sentiment)

    st.success(f"Predicted Next Price: {prediction}")