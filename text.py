import yfinance as yf

df = yf.download(
    "AAPL",
    period="1y",
    interval="1d",
    auto_adjust=True
)

print(df.head())
print(df.columns)