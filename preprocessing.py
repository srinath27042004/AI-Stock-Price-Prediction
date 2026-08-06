import pandas as pd

df = pd.read_csv("data/stock_data.csv", header=[0,1], index_col=0)

df.columns = df.columns.get_level_values(0)

df.index = pd.to_datetime(df.index)

print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands

df["SMA_20"] = SMAIndicator(close=df["Close"], window=20).sma_indicator()

df["EMA_20"] = EMAIndicator(close=df["Close"], window=20).ema_indicator()

df["RSI"] = RSIIndicator(close=df["Close"], window=14).rsi()

macd = MACD(close=df["Close"])
df["MACD"] = macd.macd()

bb = BollingerBands(close=df["Close"])
df["Upper_Band"] = bb.bollinger_hband()
df["Lower_Band"] = bb.bollinger_lband()

print(df.tail())

df.to_csv("data/processed_stock_data.csv")

print("✅ Processed data saved successfully!")