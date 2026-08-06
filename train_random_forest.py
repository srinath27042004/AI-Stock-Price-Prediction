import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib


df = pd.read_csv("data/processed_stock_data.csv")

df = df.dropna()

X = df[["Open", "High", "Low", "Volume", "SMA_20", "EMA_20", "RSI", "MACD"]]

y = df["Close"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("MAE :", mean_absolute_error(y_test, pred))
print("R2 Score :", r2_score(y_test, pred))

joblib.dump(model, "models/random_forest_model.pkl")

print("✅ Random Forest Model Saved!")