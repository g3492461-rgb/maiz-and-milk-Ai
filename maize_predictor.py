"""Maize price forecasting per market using Linear Regression on time index."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

MARKETS = ["Eldoret", "Kitale", "Nakuru"]


def train_maize_model(maize: pd.DataFrame, forecast_days: int = 14):
    if maize.empty:
        raise ValueError("No maize price data available.")

    all_forecasts = []
    metrics = {}

    for market in MARKETS:
        subset = maize[maize["Market"] == market].sort_values("Date")
        if len(subset) < 10:
            continue

        x = np.arange(len(subset)).reshape(-1, 1)
        y = subset["Price Per Bag (KES)"].values

        split = int(len(x) * 0.8)
        model = LinearRegression()
        model.fit(x[:split], y[:split])

        if split < len(x):
            preds = model.predict(x[split:])
            mae = mean_absolute_error(y[split:], preds)
            r2 = r2_score(y[split:], preds) if len(y[split:]) > 1 else float("nan")
        else:
            mae, r2 = float("nan"), float("nan")

        metrics[market] = {
            "MAE (KES)": round(mae, 0) if not np.isnan(mae) else "N/A",
            "R2 score": round(r2, 3) if not np.isnan(r2) else "N/A",
        }

        future_x = np.arange(len(subset), len(subset) + forecast_days).reshape(-1, 1)
        future_preds = model.predict(future_x)

        future_dates = pd.date_range(
            subset["Date"].max() + pd.Timedelta(days=1), periods=forecast_days
        )
        all_forecasts.append(
            pd.DataFrame(
                {
                    "Date": future_dates,
                    "Market": market,
                    "Predicted Price": [round(p, 0) for p in future_preds],
                }
            )
        )

    if not all_forecasts:
        raise ValueError("Not enough data per market to train the model.")

    forecast_df = pd.concat(all_forecasts, ignore_index=True)

    avg_pred = (
        forecast_df.groupby("Market")["Predicted Price"].mean().round(0).to_dict()
    )
    best_market = max(avg_pred, key=avg_pred.get)
    best_info = {"market": best_market, "avg_price": avg_pred[best_market]}

    return forecast_df, metrics, best_info