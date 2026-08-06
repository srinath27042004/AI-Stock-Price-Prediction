import pandas as pd
import mplfinance as mpf

df = pd.read_csv("data/stock_data.csv", header=[0,1], index_col=0)

df.columns = df.columns.get_level_values(0)

df.index = pd.to_datetime(df.index)


mpf.plot(
    df,
    type='candle',
    style='yahoo',
    volume=True,
    title='Apple Stock Candlestick Chart'
)