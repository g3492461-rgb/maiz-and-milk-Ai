# Milk and MaizeAI

An AI-powered agricultural prediction dashboard for small-scale Kenyan farmers.
Built with **Streamlit**, **Pandas**, **Scikit-learn** and **Plotly**.

## Features

| Module | Description |
|--------|-------------|
| Farmer registration | Auto-generated IDs, stored in data/farmers.csv |
| Milk recording | Daily litres per farmer |
| Milk forecast | 7-day production prediction (Linear Regression + lag features) |
| Maize prices | Tracks Eldoret, Kitale, Nakuru |
| Maize forecast | 14-day price prediction per market + best-market call |
| Dashboard | KPIs, charts, tables - all in one view |

## Quick Start

1. Create and activate a virtual environment:

       python -m venv venv
       venv\Scripts\activate

2. Install dependencies:

       pip install -r requirements.txt

3. Run the app:

       streamlit run app.py

The app auto-creates data/*.csv and seeds realistic Kenyan demo data
(4 farmers, 60 days of milk, 90 days of maize prices across 3 markets)
on first launch, so everything works immediately.

## Project Structure

    MilkAndMaizeAI/
    |-- app.py               # Streamlit UI
    |-- data_manager.py      # CSV persistence + demo seeding
    |-- milk_predictor.py    # Milk ML model
    |-- maize_predictor.py   # Maize ML model
    |-- requirements.txt
    |-- data/                # Auto-generated CSVs
    |-- README.md

## Models

### Milk Production

- Aggregates all records into a daily total time series
- Uses 3-day lag features to predict next day's litres
- Chronological 80/20 train/test split
- Evaluated with MAE (litres) and R-squared

### Maize Prices

- One model per market (Eldoret, Kitale, Nakuru)
- Trend-based Linear Regression on day index
- Evaluated with MAE (KES) and R-squared
- Recommends the market with the highest average predicted price

## Author

GitHub: @g3492461_rgb

## License

MIT
