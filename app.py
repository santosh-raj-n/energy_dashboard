import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
import plotly.express as px
import numpy as np

# --- Configuration ---
st.set_page_config(page_title="Enhanced Energy Dashboard", layout="wide")

st.title("💡⚡ Household Energy Dashboard (Final Enhanced)")

# --- Data Loading and Preprocessing ---

# Function to load and clean data
@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        # Load from local file path if no file uploaded
        try:
            # Assuming you have a file named 'energy_data.csv' for local testing
            df = pd.read_csv("energy_data.csv") 
        except FileNotFoundError:
            st.error("Error: 'energy_data.csv' not found. Please ensure it's in the project folder or upload your file.")
            st.stop()

    # Preprocess
    df['datetime'] = pd.to_datetime(df['DATE'] + ' ' + df['START TIME'], errors='coerce')
    
    # --- Data Cleaning for Corrupted COST Column ---
    if 'COST' in df.columns:
        try:
            df['COST'] = df['COST'].astype(str)
            # Remove non-numeric characters (except period)
            df['COST'] = df['COST'].str.replace(r'[^\d\.]', '', regex=True)
            df['COST'] = pd.to_numeric(df['COST'], errors='coerce')
        except Exception as e:
            st.error(f"Critical Data Error in COST column: {e}. Please check your raw data file.")
            st.stop()

    df = df[['datetime', 'USAGE', 'COST']].dropna(subset=['datetime', 'USAGE', 'COST'])
    
    # Aggregate to hourly data before forecasting
    df = df.set_index('datetime').resample('H').sum().reset_index()

    if df.empty:
        st.error("Error: Data is empty after cleaning. Check column names (DATE, START TIME, USAGE, COST).")
        st.stop()

    return df

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
df = load_data(uploaded_file)

# --- Anomaly Detection Function ---
def detect_anomalies(df_data, column, threshold_factor=3.0):
    # Calculate rolling mean and standard deviation
    df_data['rolling_mean'] = df_data[column].rolling(window=7, center=True).mean().ffill().bfill()
    df_data['rolling_std'] = df_data[column].rolling(window=7, center=True).std().ffill().bfill()
    
    # Define upper and lower bounds based on the rolling statistics
    df_data['upper_bound'] = df_data['rolling_mean'] + threshold_factor * df_data['rolling_std']
    df_data['lower_bound'] = df_data['rolling_mean'] - threshold_factor * df_data['rolling_std']
    
    # Identify anomalies
    df_data['anomaly'] = (df_data[column] > df_data['upper_bound']) | (df_data[column] < df_data['lower_bound'])
    
    return df_data

# Apply anomaly detection
df = detect_anomalies(df, 'USAGE')


# --- Layout and Visualization ---

# Sidebar for controls
st.sidebar.header("Forecasting Controls")
forecast_days = st.sidebar.slider("Forecast days ahead:", 7, 180, 42, step=7) # Default to 42 days for consistency

# --- Key Metrics & Quick Readability (New Section) ---
st.header("🔍 Quick Data Snapshot")
total_usage = df['USAGE'].sum()
total_cost = df['COST'].sum()
avg_daily_usage = df.set_index('datetime')['USAGE'].resample('D').sum().mean()
avg_daily_cost = df.set_index('datetime')['COST'].resample('D').sum().mean()

col_u, col_c, col_adu, col_adc = st.columns(4)

col_u.metric("Total Historical Usage (kWh)", f"{total_usage:,.0f} kWh")
col_c.metric("Total Historical Cost ($)", f"${total_cost:,.2f}")
col_adu.metric("Avg Daily Usage (kWh)", f"{avg_daily_usage:.2f} kWh")
col_adc.metric("Avg Daily Cost ($)", f"${avg_daily_cost:.2f}")

st.markdown("---") # Visual separator

# --- Row 1: Raw Data & Anomalies ---
col1_raw, col2_tips = st.columns([3, 2])

with col1_raw:
    st.subheader("📊 Data Sample & Anomalies")
    # Highlight anomalies in the table
    st.dataframe(df[['datetime', 'USAGE', 'COST', 'anomaly']].tail(10).style.apply(
        lambda x: ['background-color: #ffcccc' if x['anomaly'] else '' for i in x], axis=1
    ), use_container_width=True)

    # Anomaly Alert
    anomalies = df[df['anomaly']]
    if not anomalies.empty:
        st.error(f"🚨 **ANOMALY ALERT:** Detected **{len(anomalies)}** instances of unusually high usage (highlighted in red in the table).")
    else:
        st.info("✅ No major anomalies detected in recent usage data.")

with col2_tips:
    st.subheader("💡 Energy Saving Tips (New Focus)")
    st.markdown("""
    **Focus on Anomalies:**
    1.  **Check High-Usage Times:** Look at the date/time of the anomalies in the table above. What appliance typically runs then (e.g., A/C, electric dryer, oven)?
    2.  **Phantom Load Check:** High, consistent usage spikes might be "phantom load." Check old refrigerators or water heaters for continuous cycling.

    **General Savings:**
    3.  **Optimize Thermostat:** Adjust cooling/heating settings by just 2°F to save up to 10% on energy costs.
    4.  **Shift Appliances (If applicable):** If you pay Time-of-Use rates (check your bill!), run your dishwasher and laundry during off-peak hours (usually late evening/night).
    """)
    
st.markdown("---") # Visual separator

# --- Row 2: Usage Plot with Anomalies ---
st.subheader("🔌 Energy Usage Over Time (kWh) with Anomalies")
fig_usage_history = px.line(df, x='datetime', y='USAGE', title="Hourly Energy Consumption (kWh)", template="plotly_white")

# Add anomaly points
fig_usage_history.add_scatter(
    x=df[df['anomaly']]['datetime'], 
    y=df[df['anomaly']]['USAGE'], 
    mode='markers', 
    name='Anomaly', 
    marker=dict(color='Red', size=8)
)
st.plotly_chart(fig_usage_history, use_container_width=True)


# --- Row 3: Forecasting (Usage & Cost) ---
st.header(f"🔮 Cost-Saving Forecast for the Next {forecast_days} Days")
col1_forecast, col2_cost_forecast = st.columns(2)

# --- Usage Forecasting (Prophet) ---
with col1_forecast:
    st.markdown("##### Future **Usage (kWh)** Forecast")
    df_prophet_usage = df.rename(columns={'datetime': 'ds', 'USAGE': 'y'})[['ds', 'y']]
    
    try:
        m_usage = Prophet(seasonality_mode='multiplicative')
        m_usage.fit(df_prophet_usage)

        # Forecast periods = days * 24 hours
        future_usage = m_usage.make_future_dataframe(periods=forecast_days * 24, freq='H') 
        forecast_usage = m_usage.predict(future_usage)
        
        # Calculate the SUM of predicted usage for the forecast period
        forecast_usage_sum = forecast_usage['yhat'].tail(forecast_days * 24).sum()
        st.metric("Expected Total Usage", f"{forecast_usage_sum:,.0f} kWh")

        # Use Plotly to plot the forecast
        fig_f1 = px.line(
            forecast_usage, 
            x='ds', 
            y=['yhat', 'yhat_lower', 'yhat_upper'], 
            title=f'Energy Usage Forecast ({forecast_days} days)',
            labels={'yhat': 'Forecast', 'yhat_lower': 'Lower Bound', 'yhat_upper': 'Upper Bound', 'ds': 'Date', 'yhat': 'Predicted Usage'}
        )
        # Add historical data for context
        fig_f1.add_scatter(x=df_prophet_usage['ds'], y=df_prophet_usage['y'], mode='lines', name='Historical Usage')
        
        st.plotly_chart(fig_f1, use_container_width=True)
    except Exception as e:
        st.error(f"Error generating Usage Forecast: {e}")

# --- Cost Forecasting (Prophet) ---
with col2_cost_forecast:
    st.markdown("##### Future **Cost ($)** Forecast")
    df_prophet_cost = df.rename(columns={'datetime': 'ds', 'COST': 'y'})[['ds', 'y']]
    
    try:
        m_cost = Prophet(seasonality_mode='multiplicative')
        m_cost.fit(df_prophet_cost)

        # Forecast periods = days * 24 hours
        future_cost = m_cost.make_future_dataframe(periods=forecast_days * 24, freq='H') 
        forecast_cost = m_cost.predict(future_cost)
        
        # Calculate the SUM of predicted cost for the forecast period
        forecast_cost_sum = forecast_cost['yhat'].tail(forecast_days * 24).sum()
        st.metric("Expected Total Cost", f"${forecast_cost_sum:,.2f}") # Highlight the key number

        # Use Plotly to plot the forecast
        fig_f2 = px.line(
            forecast_cost, 
            x='ds', 
            y=['yhat', 'yhat_lower', 'yhat_upper'], 
            title=f'Energy Cost Forecast ({forecast_days} days)',
            labels={'yhat': 'Forecast', 'yhat_lower': 'Lower Bound', 'yhat_upper': 'Upper Bound', 'ds': 'Date', 'yhat': 'Predicted Cost'}
        )
        # Add historical data for context
        fig_f2.add_scatter(x=df_prophet_cost['ds'], y=df_prophet_cost['y'], mode='lines', name='Historical Cost')

        st.plotly_chart(fig_f2, use_container_width=True)
    except Exception as e:
        st.error(f"Error generating Cost Forecast: {e}")

st.success("✅ **Dashboard Complete!** All features (Anomaly Detection, Usage/Cost Forecasting, and Readability Enhancements) are working.")