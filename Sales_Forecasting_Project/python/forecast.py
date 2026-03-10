import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("dataset/sales_data.csv")

# Convert date column (day first format)
data['Order Date'] = pd.to_datetime(data['Order Date'], dayfirst=True)

# Aggregate daily sales
sales = data.groupby('Order Date')['Sales'].sum().reset_index()

# Rename columns for Prophet
sales = sales.rename(columns={"Order Date":"ds","Sales":"y"})

# Train model
model = Prophet()
model.fit(sales)

# Forecast next 90 days
future = model.make_future_dataframe(periods=90)
forecast = model.predict(future)

# Plot forecast
model.plot(forecast)
plt.show()

# Save forecast

forecast.to_csv("forecast_results.csv", index=False)
print("File saved successfully")

# Plot forecast
model.plot(forecast)
plt.show()