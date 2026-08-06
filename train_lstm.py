import pandas as pd
import numpy as np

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

scaled_data = scaler.fit_transform(data)

print("Scaled Data Shape:", scaled_data.shape)


X = []
y = []

sequence_length = 60

for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i-sequence_length:i])
    y.append(scaled_data[i,3])  # Close Price

X = np.array(X)
y = np.array(y)

print("X Shape :", X.shape)
print("y Shape :", y.shape)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


model = Sequential()

model.add(LSTM(64, return_sequences=True, input_shape=(X.shape[1], X.shape[2])))
model.add(Dropout(0.2))

model.add(LSTM(64))
model.add(Dropout(0.2))

model.add(Dense(25))
model.add(Dense(1))


model.compile(optimizer="adam", loss="mean_squared_error")

print(model.summary())

history = model.fit(
    X,
    y,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)


model.save("models/lstm_model.keras")

print("✅ LSTM Model Saved Successfully")