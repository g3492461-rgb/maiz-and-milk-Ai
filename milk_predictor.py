"""Milk production forecasting using Linear Regression."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


def _build_daily_series(milk: pd.DataFrame) -> pd.Series:
    daily = milk.groupby("Date")["Litres"].sum().sort_index()
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx).interpolate()
    return daily


def train_milk_model(milk: pd.DataFrame, forecast_days: int = 7):
    if milk.empty or milk["Date"].nunique() < 10:
        raise ValueError("Need at least 10 days of milk data to train the model.")

    series = _build_daily_series(milk)

    df = pd.DataFrame({"y": series.values})
    for lag in range(1, 4):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df = df.dropna()

    X = df[[f"lag_{i}" for i in range(1, 4)]].values
    y = df["y"].values

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = LinearRegression()
    model.fit(X_train, y_train)

    if len(X_test) > 0:
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds) if len(y_test) > 1 else float("nan")
    else:
        mae, r2 = float("nan"), float("nan")

    history = list(series.values[-3:])
    future_dates = pd.date_range(
        series.index.max() + pd.Timedelta(days=1), periods=forecast_days
    )
    forecast = []
    for _ in future_dates:
        x = np.array(history[-3:]).reshape(1, -1)
        yhat = float(model.predict(x)[0])
        yhat = max(yhat, 0)
        forecast.append(yhat)
        history.append(yhat)

    forecast_df = pd.DataFrame(
        {"Date": future_dates, "Predicted Litres": [round(v, 1) for v in forecast]}
    )

    metrics = {
        "MAE (litres)": round(mae, 2) if not np.isnan(mae) else "N/A",
        "R2 score": round(r2, 3) if not np.isnan(r2) else "N/A",
        "Training days": len(X_train),
        "Test days": len(X_test),
    }
    return forecast_df, metrics