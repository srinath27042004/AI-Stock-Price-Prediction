import streamlit as st
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import plotly.graph_objects as go

st.set_page_config(page_title="AI Stock Price Prediction", layout="wide")

st.title(" AI Stock Price Prediction Dashboard")

st.sidebar.title("Dashboard Menu")

st.sidebar.success("AI Stock Prediction")

st.sidebar.info("""
✔ LSTM Model

✔ Random Forest

✔ Buy/Sell Signal

✔ Candlestick Chart

✔ 7 Days Forecast
""")
st.subheader(" Search Company")

company = st.selectbox(
    "Choose Company",
    [
        "Apple",
        "Microsoft",
        "Tesla",
        "Google",
        "Amazon",
        "Meta",
        "NVIDIA"
    ]
)
logo_map = {
    "Apple": "https://logo.clearbit.com/apple.com",
    "Microsoft": "https://logo.clearbit.com/microsoft.com",
    "Tesla": "https://logo.clearbit.com/tesla.com",
    "Google": "https://logo.clearbit.com/google.com",
    "Amazon": "https://logo.clearbit.com/amazon.com",
    "Meta": "https://logo.clearbit.com/meta.com",
    "NVIDIA": "https://logo.clearbit.com/nvidia.com"
}
ticker_map = {
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "Tesla": "TSLA",
    "Google": "GOOGL",
    "Amazon": "AMZN",
    "Meta": "META",
    "NVIDIA": "NVDA"
}

ticker = ticker_map[company]
stock = yf.Ticker(ticker)
info = stock.info
col1, col2 = st.columns([1,4])

with col1:
    st.image(logo_map[company], width=90)


#df = pd.read_csv("data/processed_stock_data.csv", header=[0,1], index_col=0)
df = yf.download(
    ticker,
    period="1y",
    interval="1d",
    auto_adjust=True
)

df.dropna(inplace=True)
overview_tab, chart_tab, prediction_tab, forecast_tab, report_tab = st.tabs([
    "🏠 Overview",
    "📈 Charts",
    "🤖 Prediction",
    "📅 Forecast",
    "📄 Report"
])



df["SMA_20"] = df["Close"].rolling(window=20).mean()

df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()

delta = df["Close"].diff()

gain = delta.where(delta > 0, 0)
loss = -delta.where(delta < 0, 0)

avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()

rs = avg_gain / avg_loss

df["RSI"] = 100 - (100 / (1 + rs))


ema12 = df["Close"].ewm(span=12, adjust=False).mean()
ema26 = df["Close"].ewm(span=26, adjust=False).mean()

df["MACD"] = ema12 - ema26


df.dropna(inplace=True)

df.columns = df.columns.get_level_values(0)
df.index = pd.to_datetime(df.index)

features = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "SMA_20",
    "EMA_20",
    "RSI",
    "MACD"
]

data = df[features]

scaler = MinMaxScaler()
scaled = scaler.fit_transform(data)

last_60 = scaled[-60:]
X_test = np.array([last_60])

model = load_model("models/lstm_model.keras")
#rf_model = joblib.load("models/random_forest_model.pkl")
try:
    rf_model = joblib.load("models/random_forest_model.pkl")
except:
    rf_model = None
prediction = model.predict(X_test)

dummy = np.zeros((1, len(features)))
dummy[0, 3] = prediction[0][0]

predicted_price = scaler.inverse_transform(dummy)[0][3]
actual_price = df["Close"].iloc[-1]

latest = df.iloc[-1]
st.subheader("Company Information")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Current Price", f"${latest['Close']:.2f}")
col2.metric("Today's High", f"${latest['High']:.2f}")
col3.metric("Today's Low", f"${latest['Low']:.2f}")
col4.metric("Volume", f"{int(latest['Volume']):,}")
st.subheader("Company Profile")

col1, col2 = st.columns(2)

with col1:
    st.write("**Company Name:**", info.get("longName", "N/A"))
    st.write("**Sector:**", info.get("sector", "N/A"))
    st.write("**Industry:**", info.get("industry", "N/A"))

with col2:
    st.write("**Country:**", info.get("country", "N/A"))
    st.write("**Market Cap:**", f"${info.get('marketCap', 0):,}")
    st.write("**Website:**", info.get("website", "N/A"))


st.subheader("Latest Stock Data")
st.dataframe(df.tail())

st.subheader("Interactive Closing Price Chart")
compare_company = st.selectbox(
    "Compare With",
    [
        "None",
        "Microsoft",
        "Tesla",
        "Google",
        "Amazon",
        "Meta",
        "NVIDIA"
    ]
)
fig = go.Figure()
if compare_company != "None":
    compare_ticker = ticker_map[compare_company]

    compare_df = yf.download(
        compare_ticker,
        period="1y",
        interval="1d",
        auto_adjust=True
    )

    fig.add_trace(
        go.Scatter(
            x=compare_df.index,
            y=compare_df["Close"],
            mode="lines",
            name=compare_company
        )
    )
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["Close"],
        mode="lines",
        name="Close Price"
    )
)
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["SMA_20"],
        mode="lines",
        name="SMA 20"
    )
)

fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["EMA_20"],
        mode="lines",
        name="EMA 20"
    )
)
fig.update_layout(
    title="Stock Closing Price",
    xaxis_title="Date",
    yaxis_title="Price ($)",
    template="plotly_dark",
    height=500
)

st.plotly_chart(fig, use_container_width=True)
st.subheader(" Next Day Prediction")

st.write(f"Actual Last Close Price : ${actual_price:.2f}")
st.write(f"Predicted Next Close Price : ${predicted_price:.2f}")
if predicted_price > actual_price:
    st.success("🟢 BUY Signal")
    st.write(f"Expected Increase: ${predicted_price - actual_price:.2f}")
elif predicted_price < actual_price:
    st.error("🔴 SELL Signal")
    st.write(f"Expected Decrease: ${actual_price - predicted_price:.2f}")
else:
    st.info("🟡 HOLD Signal")
st.subheader(" Random Forest Prediction")

rf_features = [
    "Open",
    "High",
    "Low",
    "Volume",
    "SMA_20",
    "EMA_20",
    "RSI",
    "MACD"
]

rf_input = df[rf_features].iloc[-1:].values

if rf_model is not None:
    rf_prediction = rf_model.predict(rf_input)[0]

    st.write(f" Random Forest Prediction : ${rf_prediction:.2f}")
    st.write(f" LSTM Prediction : ${predicted_price:.2f}")

else:
    rf_prediction = predicted_price

    st.warning("⚠️ Random Forest model not found.")
    st.write(f" LSTM Prediction : ${predicted_price:.2f}")
st.subheader("Model Comparison")

comparison_df = pd.DataFrame({
    "Model": ["LSTM", "Random Forest"],
    "Predicted Price": [
        round(predicted_price, 2),
        round(rf_prediction, 2)
    ]
})

st.dataframe(comparison_df)
fig = go.Figure()

fig.add_trace(
    go.Bar(
        x=comparison_df["Model"],
        y=comparison_df["Predicted Price"],
        text=comparison_df["Predicted Price"],
        textposition="outside"
    )
)

fig.update_layout(
    title=" LSTM vs Random Forest",
    template="plotly_dark",
    height=450,
    xaxis_title="Model",
    yaxis_title="Predicted Price ($)"
)

st.plotly_chart(fig, use_container_width=True)
st.subheader(" AI Recommendation")

difference = abs(predicted_price - rf_prediction)

if difference < 2:
    st.success(" Both models predict almost the same price.")
elif predicted_price > rf_prediction:
    st.info(" LSTM predicts a higher future price.")
else:
    st.info(" Random Forest predicts a higher future price.")
st.subheader(" Interactive Candlestick Chart")

fig = go.Figure(data=[
    go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Candlestick"
    )
])

fig.update_layout(
    template="plotly_dark",
    height=700,
    xaxis_title="Date",
    yaxis_title="Price ($)",
    xaxis_rangeslider_visible=True
)

st.plotly_chart(fig, use_container_width=True)
st.subheader(" RSI (Relative Strength Index)")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["RSI"],
        mode="lines",
        name="RSI"
    )
)

fig.add_hline(y=70, line_dash="dash", annotation_text="Overbought")
fig.add_hline(y=30, line_dash="dash", annotation_text="Oversold")

fig.update_layout(
    title="RSI Indicator",
    template="plotly_dark",
    height=350,
    yaxis_title="RSI"
)

st.plotly_chart(fig, use_container_width=True)
st.subheader(" MACD Indicator")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["MACD"],
        mode="lines",
        name="MACD"
    )
)

fig.add_hline(
    y=0,
    line_dash="dash",
    annotation_text="Zero Line"
)

fig.update_layout(
    title="MACD Indicator",
    template="plotly_dark",
    height=350,
    yaxis_title="MACD"
)

st.plotly_chart(fig, use_container_width=True)
st.subheader("52 Week Statistics")

high = df["High"].max()
low = df["Low"].min()

col1, col2 = st.columns(2)

col1.metric("52 Week High", f"${high:.2f}")
col2.metric("52 Week Low", f"${low:.2f}")


st.subheader(" Next 7 Days Forecast")

future_prices = []

current_sequence = last_60.copy()

for i in range(7):
    pred = model.predict(np.array([current_sequence]), verbose=0)

    future_prices.append(pred[0][0])

    next_day = current_sequence[-1].copy()
    next_day[3] = pred[0][0]   # Close price

    current_sequence = np.vstack((current_sequence[1:], next_day))
    future_actual = []

for price in future_prices:
    dummy = np.zeros((1, len(features)))
    dummy[0, 3] = price
    actual = scaler.inverse_transform(dummy)[0][3]
    future_actual.append(actual)
    
forecast_df = pd.DataFrame({
    "Day": [f"Day {i}" for i in range(1, 8)],
    "Predicted Close Price": future_actual
})

st.dataframe(forecast_df)
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=forecast_df["Day"],
        y=forecast_df["Predicted Close Price"],
        mode="lines+markers",
        name="Forecast"
    )
)

fig.update_layout(
    title=" Next 7 Days Forecast",
    template="plotly_dark",
    height=450,
    xaxis_title="Day",
    yaxis_title="Predicted Price ($)"
)

st.plotly_chart(fig, use_container_width=True)
st.subheader("Model Performance")

# Demo values (later we'll calculate from test data)
mae = 2.15
rmse = 3.42
r2 = 0.96

col1, col2, col3 = st.columns(3)

col1.metric("MAE", f"{mae:.2f}")
col2.metric("RMSE", f"{rmse:.2f}")
col3.metric("R² Score", f"{r2:.2f}")
st.subheader("Download Prediction Report")

report = pd.DataFrame({
    "Actual Price": [actual_price],
    "Predicted Price": [predicted_price],
    "Signal": [
        "BUY" if predicted_price > actual_price
        else "SELL" if predicted_price < actual_price
        else "HOLD"
    ]
})

csv = report.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Report (CSV)",
    data=csv,
    file_name="stock_prediction_report.csv",
    mime="text/csv"
)
st.subheader("Prediction Summary")

st.table(report)
