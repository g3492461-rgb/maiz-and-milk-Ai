"""Milk and MaizeAI - Streamlit dashboard.
Run with:  streamlit run app.py"""
import streamlit as st
import pandas as pd
import plotly.express as px

import data_manager as dm
from milk_predictor import train_milk_model
from maize_predictor import train_maize_model, MARKETS

st.set_page_config(
    page_title="Milk and MaizeAI",
    layout="wide",
)

if "storage_ready" not in st.session_state:
    dm.init_storage(seed_demo_data=True)
    st.session_state["storage_ready"] = True

farmers = dm.load_farmers()
milk = dm.load_milk()
maize = dm.load_maize()

st.title("Milk and MaizeAI")
st.caption("AI-Based Agricultural Prediction System for Small-Scale Kenyan Farmers")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Registered Farmers", len(farmers))
c2.metric("Total Milk Recorded", f"{milk['Litres'].sum():,.1f} L" if not milk.empty else "0 L")
c3.metric("Milk Records", len(milk))
c4.metric("Markets Tracked", len(MARKETS))

st.divider()

tab_dash, tab_farmer, tab_milk, tab_maize, tab_predict, tab_about = st.tabs(
    [
        "Dashboard",
        "Register Farmer",
        "Record Milk",
        "Maize Prices",
        "Predictions",
        "About",
    ]
)

# ---------- DASHBOARD ----------
with tab_dash:
    st.header("Milk Production Overview")
    if not milk.empty:
        daily = (
            milk.groupby("Date")["Litres"]
            .sum()
            .reset_index()
            .sort_values("Date")
        )
        fig = px.line(
            daily,
            x="Date",
            y="Litres",
            markers=True,
            title="Total Daily Milk Production",
            color_discrete_sequence=["#2e7d32"],
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Recent Milk Records (last 10)")
        st.dataframe(
            milk.sort_values("Date", ascending=False).head(10),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No milk records available yet.")

    st.subheader("Registered Farmers")
    if not farmers.empty:
        st.dataframe(farmers, use_container_width=True, hide_index=True)
    else:
        st.info("No farmers registered yet.")

# ---------- REGISTER FARMER ----------
with tab_farmer:
    st.header("Register a Farmer")
    with st.form("farmer_form"):
        name = st.text_input("Farmer's Full Name")
        location = st.text_input("Farmer's Location (e.g. Eldoret, Kitale, Nakuru)")
        submitted = st.form_submit_button("Register Farmer")

    if submitted:
        if name.strip() and location.strip():
            fid = dm.add_farmer(name, location)
            st.success(f"Farmer registered successfully! ID: {fid}")
            st.rerun()
        else:
            st.error("Please enter both the farmer's name and location.")

# ---------- RECORD MILK ----------
with tab_milk:
    st.header("Record Daily Milk Production")
    farmers = dm.load_farmers()
    if not farmers.empty:
        farmer_id = st.selectbox(
            "Select Farmer",
            farmers["Farmer ID"].tolist(),
            format_func=lambda x: farmers.loc[
                farmers["Farmer ID"] == x, "Name"
            ].iloc[0],
        )
        record_date = st.date_input("Recording Date")
        litres = st.number_input(
            "Milk Produced (Litres)", min_value=0.1, step=0.5, value=15.0
        )
        if st.button("Save Milk Record"):
            dm.add_milk_record(farmer_id, record_date, float(litres))
            st.success("Milk production record saved successfully!")
            st.rerun()
    else:
        st.warning("Register a farmer first before recording milk.")

# ---------- MAIZE PRICES ----------
with tab_maize:
    st.header("Maize Market Prices")
    maize = dm.load_maize()
    if not maize.empty:
        piv = maize.pivot_table(
            index="Date", columns="Market", values="Price Per Bag (KES)"
        )
        fig = px.line(
            piv,
            title="Maize Price Trends (KES per 90kg bag)",
            markers=False,
        )
        fig.update_layout(template="plotly_white", yaxis_title="Price (KES)")
        st.plotly_chart(fig, use_container_width=True)

        latest = (
            maize.sort_values("Date")
            .groupby("Market")
            .tail(1)
            .sort_values("Price Per Bag (KES)", ascending=False)
        )
        st.subheader("Latest Price per Market")
        st.dataframe(
            latest[["Market", "Date", "Price Per Bag (KES)"]],
            use_container_width=True,
            hide_index=True,
        )
        top = latest.iloc[0]
        st.success(
            f"TOP MARKET: {top['Market']} currently offers the highest price: "
            f"KES {top['Price Per Bag (KES)']:,.0f} per bag."
        )
    else:
        st.info("No maize price data available.")

# ---------- PREDICTIONS ----------
with tab_predict:
    st.header("AI Predictions")

    st.subheader("Milk Production Forecast (Next 7 Days)")
    milk = dm.load_milk()
    if not milk.empty and milk["Date"].nunique() >= 10:
        try:
            forecast_df, metrics = train_milk_model(milk, forecast_days=7)
            col_a, col_b = st.columns([2, 1])
            with col_a:
                hist_daily = milk.groupby("Date")["Litres"].sum().reset_index()
                fig = px.line(
                    hist_daily,
                    x="Date",
                    y="Litres",
                    title="Historical vs Predicted Milk",
                )
                fig.add_scatter(
                    x=forecast_df["Date"],
                    y=forecast_df["Predicted Litres"],
                    mode="lines+markers",
                    name="Forecast",
                    line=dict(color="orange", dash="dash"),
                )
                fig.update_layout(template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)
            with col_b:
                st.metric(
                    "Expected Total (7d)",
                    f"{forecast_df['Predicted Litres'].sum():,.1f} L",
                )
                st.write("**Model performance**")
                for k, v in metrics.items():
                    st.write(f"- {k}: **{v}**")
            st.dataframe(forecast_df, use_container_width=True, hide_index=True)
        except Exception as e:
            st.error(f"Milk model could not train: {e}")
    else:
        st.info("Need at least 10 days of milk data for a forecast.")

    st.divider()

    st.subheader("Maize Price Forecast (Next 14 Days)")
    maize = dm.load_maize()
    if not maize.empty:
        try:
            mforecast, mmetrics, best = train_maize_model(maize, forecast_days=14)
            fig = px.line(
                mforecast,
                x="Date",
                y="Predicted Price",
                color="Market",
                markers=True,
                title="Forecasted Maize Prices per Market",
            )
            fig.update_layout(template="plotly_white", yaxis_title="KES / bag")
            st.plotly_chart(fig, use_container_width=True)

            st.success(
                f"Highest average predicted price: {best['market']} "
                f"at approx. KES {best['avg_price']:,.0f} per bag."
            )

            c1, c2, c3 = st.columns(3)
            for col, (mkt, mt) in zip([c1, c2, c3], mmetrics.items()):
                col.metric(mkt, f"MAE: {mt['MAE (KES)']}")
                col.caption(f"R2: {mt['R2 score']}")

            st.dataframe(mforecast, use_container_width=True, hide_index=True)
        except Exception as e:
            st.error(f"Maize model could not train: {e}")
    else:
        st.info("No maize data available.")

# ---------- ABOUT ----------
with tab_about:
    st.header("About Milk and MaizeAI")
    st.markdown(
        """
**Milk and MaizeAI** is an AI-powered agricultural information and youth
employment platform that helps small-scale Kenyan farmers make better
production and marketing decisions.

### Features
- Farmer registration with automatic ID assignment
- Daily milk recording with per-farmer history
- Milk production forecasting using a supervised Linear Regression
  model with 3-day lag features
- Maize price tracking across Eldoret, Kitale and Nakuru markets
- Maize price forecasting using a trend-based Linear Regression model
  trained per market, with MAE and R-squared evaluation
- Best-market recommendation based on average predicted price

### Tech Stack
Python - Streamlit - Pandas - Scikit-learn - Plotly

### Beneficiaries
1. Farmers - better access to information and predictions
2. Youth - digital skills, agritech entrepreneurship and employment

Built as part of the Milk and MaizeAI project assignment.
        """
    )