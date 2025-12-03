#!/usr/bin/env python
# coding: utf-8

# ============================================================
# 📊 Time Series Forecasting using LSTM
# ============================================================
# This script demonstrates how to:
# 1. Generate synthetic time series data (trend + seasonality + noise).
# 2. Prepare the data using sliding windows for supervised learning.
# 3. Train a Bidirectional LSTM network to forecast future values.
# 4. Visualize predictions against validation data.
# 5. Quantify performance with statistical metrics.
#
# Designed as a recruiter‑friendly tutorial: clear storytelling,
# strong visuals, and quantitative evaluation.
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style('whitegrid')
import tensorflow as tf
keras = tf.keras

# ------------------------------------------------------------
# Utility function: plot a time series
# ------------------------------------------------------------
def plot_series(time, series, format="-", start=0, end=None, label=None):
    """
    Plot a time series with optional label.
    Args:
        time (array): x-axis values (e.g., days).
        series (array): y-axis values (e.g., measurements).
        format (str): line style.
        label (str): legend label.
    """
    plt.plot(time[start:end], series[start:end], format, label=label)
    plt.xlabel("Time"); plt.ylabel("Value")
    if label: plt.legend(fontsize=14)
    plt.grid(True)

# ------------------------------------------------------------
# Components for synthetic time series
# ------------------------------------------------------------
def trend(time, slope=0):
    return slope * time

def seasonal_pattern(season_time):
    return np.where(season_time < 0.4,
                    np.cos(season_time * 2 * np.pi),
                    1 / np.exp(3 * season_time))

def seasonality(time, period, amplitude=1, phase=0):
    season_time = ((time + phase) % period) / period
    return amplitude * seasonal_pattern(season_time)

def white_noise(time, noise_level=1, seed=None):
    rnd = np.random.RandomState(seed)
    return rnd.randn(len(time)) * noise_level

# ------------------------------------------------------------
# Build synthetic dataset
# ------------------------------------------------------------
time = np.arange(4 * 365 + 1)   # 4 years of daily data
baseline, slope, amplitude = 10, 0.05, 40

series = baseline + trend(time, slope) + seasonality(time, 365, amplitude)
series += white_noise(time, noise_level=5, seed=42)

plt.figure(figsize=(8,4))
plot_series(time, series, label="Synthetic Series")
plt.show()

# ------------------------------------------------------------
# Sliding window dataset preparation
# ------------------------------------------------------------
def window_dataset(series, window_size, batch_size=32, shuffle_buffer=1000):
    dataset = tf.data.Dataset.from_tensor_slices(series)
    dataset = dataset.window(window_size + 1, shift=1, drop_remainder=True)
    dataset = dataset.flat_map(lambda window: window.batch(window_size + 1))
    dataset = dataset.shuffle(shuffle_buffer)
    dataset = dataset.map(lambda window: (window[:-1], window[-1]))
    return dataset.batch(batch_size).prefetch(1)

# ------------------------------------------------------------
# Train / Validation split
# ------------------------------------------------------------
split_time = 1000
time_train, X_train = time[:split_time], series[:split_time]
time_valid, X_valid = time[split_time:], series[split_time:]

plt.figure(figsize=(8,4))
plot_series(time_train, X_train, label="Training")
plot_series(time_valid, X_valid, label="Validation")
plt.show()

# ------------------------------------------------------------
# Build LSTM Model
# ------------------------------------------------------------
keras.backend.clear_session()
tf.random.set_seed(42); np.random.seed(42)

window_size = 30
train_set = window_dataset(X_train, window_size)
valid_set = window_dataset(X_valid, window_size)

# Model architecture: Bidirectional LSTM layers
model = keras.models.Sequential([
    keras.layers.Lambda(lambda x: tf.expand_dims(x, axis=-1), input_shape=[None]),
    keras.layers.Bidirectional(keras.layers.LSTM(32, return_sequences=True)),
    keras.layers.Bidirectional(keras.layers.LSTM(32)),
    keras.layers.Dense(1),
    keras.layers.Lambda(lambda x: x * 200.0)  # scaling output
])

model.summary()

optimizer = keras.optimizers.SGD(learning_rate=1e-7, momentum=0.9)
model.compile(loss=keras.losses.Huber(), optimizer=optimizer, metrics=['mae'])

history = model.fit(train_set, epochs=100)

# ------------------------------------------------------------
# Forecasting
# ------------------------------------------------------------
forecast = []
for time_index in range(split_time - window_size, len(series) - window_size):
    input_window = series[time_index:time_index + window_size][np.newaxis]
    prediction = model.predict(input_window)
    forecast.append(prediction)

results = np.array(forecast)[:, 0, 0]

plt.figure(figsize=(10,6))
plot_series(time_valid, X_valid, label="Validation")
plot_series(time_valid, results, label="Forecast")
plt.show()

# ------------------------------------------------------------
# Statistical Interpretation: Evaluate Forecast Performance
# ------------------------------------------------------------
from sklearn.metrics import mean_absolute_error, mean_squared_error

mae = mean_absolute_error(X_valid, results)
rmse = np.sqrt(mean_squared_error(X_valid, results))

print("📊 Forecast Evaluation Metrics")
print(f"Mean Absolute Error (MAE): {mae:.3f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.3f}")

errors = X_valid - results
plt.figure(figsize=(8,4))
plt.hist(errors, bins=50, edgecolor='k')
plt.title("Error Distribution (Validation - Forecast)")
plt.xlabel("Error Value"); plt.ylabel("Frequency")
plt.show()

# ------------------------------------------------------------
# 📝 Executive-Style Summary
# ------------------------------------------------------------
print("\n============================================================")
print("Executive Summary")
print("============================================================")
print("This project demonstrates an end-to-end workflow for time series forecasting using LSTM:")
print("1. Synthetic data creation with baseline, trend, seasonality, and noise.")
print("2. Sliding window preparation for supervised learning.")
print("3. Bidirectional LSTM network training with TensorFlow/Keras.")
print("4. Forecast visualization against validation data.")
print("5. Quantitative evaluation using MAE and RMSE.")
print("\nKey Takeaway: LSTMs capture sequential dependencies more effectively than dense networks,")
print("making them well-suited for noisy, real-world time series forecasting tasks.")
print("============================================================")