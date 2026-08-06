import yfinance as yf

print("Downloading data...")

try:
    data = yf.download("AAPL", period="10y", interval="1d")

    print(data.head())

    data.to_csv("data/stock_data.csv")

    print("✅ Data Downloaded Successfully")

except Exception as e:
    print("Error:", e)