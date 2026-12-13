"""Data layer for Milk and MaizeAI.
Handles CSV persistence for farmers, milk records and maize prices."""
import os
import pandas as pd
from datetime import datetime, timedelta
import random

DATA_DIR = "data"
FARMERS_FILE = os.path.join(DATA_DIR, "farmers.csv")
MILK_FILE = os.path.join(DATA_DIR, "milk_records.csv")
MAIZE_FILE = os.path.join(DATA_DIR, "maize_prices.csv")


def _ensure_dir():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)


def init_storage(seed_demo_data: bool = True):
    """Create CSV files with headers if missing. Optionally seed demo data."""
    _ensure_dir()

    if not os.path.exists(FARMERS_FILE):
        pd.DataFrame(columns=["Farmer ID", "Name", "Location"]).to_csv(
            FARMERS_FILE, index=False
        )

    if not os.path.exists(MILK_FILE):
        pd.DataFrame(columns=["Farmer ID", "Date", "Litres"]).to_csv(
            MILK_FILE, index=False
        )

    if not os.path.exists(MAIZE_FILE):
        pd.DataFrame(
            columns=["Date", "Market", "Price Per Bag (KES)"]
        ).to_csv(MAIZE_FILE, index=False)

    if seed_demo_data:
        _seed_if_empty()


def _seed_if_empty():
    """Populate with realistic Kenyan sample data the first time only."""
    farmers = pd.read_csv(FARMERS_FILE)
    if farmers.empty:
        demo_farmers = pd.DataFrame(
            [
                {"Farmer ID": "F001", "Name": "Joseph Kimani", "Location": "Eldoret"},
                {"Farmer ID": "F002", "Name": "Mary Wanjiku", "Location": "Kitale"},
                {"Farmer ID": "F003", "Name": "Peter Otieno", "Location": "Nakuru"},
                {"Farmer ID": "F004", "Name": "Grace Chebet", "Location": "Eldoret"},
            ]
        )
        demo_farmers.to_csv(FARMERS_FILE, index=False)

    milk = pd.read_csv(MILK_FILE)
    if milk.empty:
        rows = []
        base_date = datetime.today() - timedelta(days=60)
        baselines = {"F001": 18.0, "F002": 22.0, "F003": 15.5, "F004": 20.0}
        random.seed(42)
        for day in range(60):
            date = (base_date + timedelta(days=day)).strftime("%Y-%m-%d")
            for fid, base in baselines.items():
                litres = base + day * 0.05 + random.uniform(-2.0, 2.0)
                rows.append(
                    {"Farmer ID": fid, "Date": date, "Litres": round(litres, 1)}
                )
        pd.DataFrame(rows).to_csv(MILK_FILE, index=False)

    maize = pd.read_csv(MAIZE_FILE)
    if maize.empty:
        rows = []
        markets = {"Eldoret": 3200, "Kitale": 3050, "Nakuru": 3300}
        random.seed(7)
        base_date = datetime.today() - timedelta(days=90)
        for day in range(90):
            date = (base_date + timedelta(days=day)).strftime("%Y-%m-%d")
            for market, base in markets.items():
                price = base + day * 4 + random.uniform(-120, 120)
                rows.append(
                    {
                        "Date": date,
                        "Market": market,
                        "Price Per Bag (KES)": round(price, 0),
                    }
                )
        pd.DataFrame(rows).to_csv(MAIZE_FILE, index=False)


def load_farmers() -> pd.DataFrame:
    return pd.read_csv(FARMERS_FILE)


def add_farmer(name: str, location: str) -> str:
    farmers = load_farmers()
    farmer_id = f"F{len(farmers) + 1:03d}"
    new = pd.DataFrame(
        [{"Farmer ID": farmer_id, "Name": name.strip(), "Location": location.strip()}]
    )
    farmers = pd.concat([farmers, new], ignore_index=True)
    farmers.to_csv(FARMERS_FILE, index=False)
    return farmer_id


def load_milk() -> pd.DataFrame:
    df = pd.read_csv(MILK_FILE)
    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"])
    return df


def add_milk_record(farmer_id: str, date, litres: float):
    milk = pd.read_csv(MILK_FILE)
    new = pd.DataFrame(
        [{"Farmer ID": farmer_id, "Date": str(date), "Litres": litres}]
    )
    milk = pd.concat([milk, new], ignore_index=True)
    milk.to_csv(MILK_FILE, index=False)


def load_maize() -> pd.DataFrame:
    df = pd.read_csv(MAIZE_FILE)
    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"])
    return df


def add_maize_price(date, market: str, price: float):
    df = pd.read_csv(MAIZE_FILE)
    new = pd.DataFrame(
        [{"Date": str(date), "Market": market, "Price Per Bag (KES)": price}]
    )
    df = pd.concat([df, new], ignore_index=True)
    df.to_csv(MAIZE_FILE, index=False)
