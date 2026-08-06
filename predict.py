import pandas as pd
import numpy as np

from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler


df = pd.read_csv("data/processed_stock_data.csv")
df = df.dropna()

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

prediction = model.predict(X_test)

print("Scaled Prediction:", prediction)
import matplotlib.pyplot as plt


actual_price = df["Close"].iloc[-1]


dummy = np.zeros((1, len(features)))
dummy[0, 3] = prediction[0][0]   # Close column

predicted_price = scaler.inverse_transform(dummy)[0][3]

print(f"Actual Last Close Price : ${actual_price:.2f}")
print(f"Predicted Next Close Price : ${predicted_price:.2f}")


plt.figure(figsize=(8,5))
plt.bar(["Actual", "Predicted"], [actual_price, predicted_price])
plt.title("Stock Price Prediction")
plt.ylabel("Price ($)")
plt.show()