import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Load the data
print("Loading data...")
load_df = pd.read_csv('data/actual_load.csv')
weather_df = pd.read_csv('data/actual_weather_all_ws.csv')

# Convert datetime columns to datetime objects
load_df['datetime'] = pd.to_datetime(load_df['datetime'], utc=True)
weather_df['datetime'] = pd.to_datetime(weather_df['datetime'], utc=True)

print(f"Load data shape: {load_df.shape}")
print(f"Load data date range: {load_df['datetime'].min()} to {load_df['datetime'].max()}")
print(f"Weather data shape: {weather_df.shape}")
print(f"Weather data date range: {weather_df['datetime'].min()} to {weather_df['datetime'].max()}")

# Merge load and weather data
df = load_df.merge(weather_df, on='datetime', how='inner')
print(f"Merged data shape: {df.shape}")

# Create time-based features
df['hour'] = df['datetime'].dt.hour
df['day_of_week'] = df['datetime'].dt.dayofweek
df['day_of_year'] = df['datetime'].dt.dayofyear
df['month'] = df['datetime'].dt.month
df['quarter'] = df['datetime'].dt.quarter

# Create cyclical features for hours (sine and cosine transformations)
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

# Create cyclical features for day of week
df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

# Create cyclical features for day of year
df['doy_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
df['doy_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)

# Lag features (previous 24 hours)
df['load_lag_1'] = df['load_mw'].shift(1)
df['load_lag_24'] = df['load_mw'].shift(24)
df['load_lag_168'] = df['load_mw'].shift(168)  # 1 week

# Rolling mean features
df['load_rolling_mean_24'] = df['load_mw'].rolling(window=24).mean()
df['load_rolling_std_24'] = df['load_mw'].rolling(window=24).std()

# Drop NaN values created by lag and rolling features
df = df.dropna()

print(f"Data shape after feature engineering: {df.shape}")

# Prepare training data (up to 2024-12-31)
train_data = df[df['datetime'] < '2025-01-01']
print(f"Training data shape: {train_data.shape}")

# Features to use for prediction
feature_cols = [
    'avg_all_ws_temp', 
    'hour', 'day_of_week', 'month', 'quarter',
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'doy_sin', 'doy_cos',
    'load_lag_1', 'load_lag_24', 'load_lag_168',
    'load_rolling_mean_24', 'load_rolling_std_24'
]

X_train = train_data[feature_cols]
y_train = train_data['load_mw']

print(f"Training features shape: {X_train.shape}")

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train Gradient Boosting model
print("\nTraining model...")
model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=7,
    subsample=0.8,
    random_state=42,
    verbose=0
)
model.fit(X_train_scaled, y_train)
print("Model training complete!")

# Generate predictions for 2025
print("\nGenerating predictions for 2025...")
start_date = pd.Timestamp('2025-01-01 00:00:00', tz='UTC')
end_date = pd.Timestamp('2025-12-31 23:00:00', tz='UTC')
forecast_dates = pd.date_range(start=start_date, end=end_date, freq='H')

# Get weather data for 2025
weather_2025 = weather_df[
    (weather_df['datetime'] >= '2025-01-01') & 
    (weather_df['datetime'] <= '2025-12-31 23:00:00')
].copy()

print(f"Weather data for 2025: {len(weather_2025)} records")

if len(weather_2025) < len(forecast_dates):
    print("Warning: Not enough weather data for full year 2025. Using available data and forward-filling.")
    weather_2025 = weather_df[weather_df['datetime'] >= '2025-01-01'].copy()
    weather_2025 = weather_2025.set_index('datetime').reindex(forecast_dates).fillna(method='ffill')
    weather_2025 = weather_2025.reset_index().rename(columns={'index': 'datetime'})
    weather_2025['datetime'] = weather_2025['datetime'].dt.tz_localize('UTC', ambiguous='NaT', nonexistent='NaT')

# Create forecasting dataframe
forecast_df = pd.DataFrame({'datetime': forecast_dates})
forecast_df = forecast_df.merge(weather_2025[['datetime', 'avg_all_ws_temp']], on='datetime', how='left')
forecast_df['avg_all_ws_temp'] = forecast_df['avg_all_ws_temp'].fillna(forecast_df['avg_all_ws_temp'].mean())

# Add time features
forecast_df['hour'] = forecast_df['datetime'].dt.hour
forecast_df['day_of_week'] = forecast_df['datetime'].dt.dayofweek
forecast_df['day_of_year'] = forecast_df['datetime'].dt.dayofyear
forecast_df['month'] = forecast_df['datetime'].dt.month
forecast_df['quarter'] = forecast_df['datetime'].dt.quarter

forecast_df['hour_sin'] = np.sin(2 * np.pi * forecast_df['hour'] / 24)
forecast_df['hour_cos'] = np.cos(2 * np.pi * forecast_df['hour'] / 24)
forecast_df['dow_sin'] = np.sin(2 * np.pi * forecast_df['day_of_week'] / 7)
forecast_df['dow_cos'] = np.cos(2 * np.pi * forecast_df['day_of_week'] / 7)
forecast_df['doy_sin'] = np.sin(2 * np.pi * forecast_df['day_of_year'] / 365)
forecast_df['doy_cos'] = np.cos(2 * np.pi * forecast_df['day_of_year'] / 365)

# For lag features, we'll use the last known values and iterate predictions
# Get last 168 hours of training data for lags
last_hours_train = df.tail(168).copy()

# Initialize predictions list
predictions = []
last_load_1 = last_hours_train['load_mw'].iloc[-1]
last_load_24 = last_hours_train['load_mw'].iloc[-24]
last_load_168 = last_hours_train['load_mw'].iloc[0]

# Use rolling mean from last training period
rolling_window = last_hours_train['load_mw'].values

for idx in range(len(forecast_df)):
    row = forecast_df.iloc[idx]
    
    # Create rolling statistics from recent predictions
    if len(rolling_window) >= 24:
        rolling_mean_24 = np.mean(rolling_window[-24:])
        rolling_std_24 = np.std(rolling_window[-24:])
    else:
        rolling_mean_24 = np.mean(rolling_window)
        rolling_std_24 = np.std(rolling_window) if len(rolling_window) > 1 else 0
    
    # Create feature array for this sample
    X_sample = np.array([
        row['avg_all_ws_temp'],
        row['hour'], row['day_of_week'], row['month'], row['quarter'],
        row['hour_sin'], row['hour_cos'], row['dow_sin'], row['dow_cos'], 
        row['doy_sin'], row['doy_cos'],
        last_load_1, last_load_24, last_load_168,
        rolling_mean_24, rolling_std_24
    ]).reshape(1, -1)
    
    # Scale and predict
    X_sample_scaled = scaler.transform(X_sample)
    pred = model.predict(X_sample_scaled)[0]
    predictions.append(pred)
    
    # Update lags for next iteration
    rolling_window = np.append(rolling_window, pred)
    last_load_1 = pred
    
    if idx >= 23:
        last_load_24 = rolling_window[-24]
    if idx >= 167:
        last_load_168 = rolling_window[-168]

forecast_df['predicted_load_mw'] = predictions

# Create final output
output_df = forecast_df[['datetime', 'predicted_load_mw']].copy()
output_df = output_df.reset_index(drop=True)

print(f"\nForecast summary:")
print(f"Total predictions: {len(output_df)}")
print(f"Date range: {output_df['datetime'].min()} to {output_df['datetime'].max()}")
print(f"Mean predicted load: {output_df['predicted_load_mw'].mean():.2f} MW")
print(f"Min predicted load: {output_df['predicted_load_mw'].min():.2f} MW")
print(f"Max predicted load: {output_df['predicted_load_mw'].max():.2f} MW")

# Save predictions
output_df.to_csv('load_forecast_2025.csv', index=False)
print("\nForecast saved to 'load_forecast_2025.csv'")

# Display first and last rows
print("\nFirst 10 predictions:")
print(output_df.head(10))
print("\nLast 10 predictions:")
print(output_df.tail(10))
