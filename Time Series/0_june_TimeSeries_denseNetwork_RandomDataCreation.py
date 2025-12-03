#!/usr/bin/env python
# coding: utf-8

# ============================================================
# 📊 Dense Network with Random Data Creation
# ============================================================
# This script demonstrates how to:
# 1. Generate synthetic time series data (trend + seasonality + noise).
# 2. Prepare the data using sliding windows for supervised learning.
# 3. Train a simple dense neural network to forecast future values.
# 4. Visualize predictions against validation data.
# 5. Quantify performance with statistical metrics.
#
# Think of this as a mini-lab for recruiters or collaborators:
# it shows both coding ability and storytelling clarity.
# ============================================================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style('whitegrid')
keras = tf.keras

# ------------------------------------------------------------
# Utility function: plot a time series
# ------------------------------------------------------------
def plot_series(time, series, format="-", label=None):
    """
    Plot a time series with optional label.
    Args:
        time (array): x-axis values (e.g., days).
        series (array): y-axis values (e.g., measurements).
        format (str): line style.
        label (str): legend label.
    """
    plt.plot(time, series, format, label=label)
    plt.xlabel("Time")
    plt.ylabel("Value")
    if label:
        plt.legend(fontsize=14)
    plt.grid(True)

# ------------------------------------------------------------
# Trend component: a simple linear slope
# ------------------------------------------------------------
def trend(time, slope=0):
    # Imagine a straight line slowly climbing or falling
    return slope * time

# ------------------------------------------------------------
# Seasonality component: repeating yearly pattern
# ------------------------------------------------------------
def seasonal_pattern(season_time):
    # First 40%: smooth cosine wave
    # Remaining 60%: sharp exponential drop
    return np.where(season_time < 0.4,
                    np.cos(season_time * 2 * np.pi),
                    1 / np.exp(3 * season_time))

def seasonality(time, period, amplitude=1, phase=0):
    # Normalize time into [0,1] fraction of the season
    season_time = ((time + phase) % period) / period
    return amplitude * seasonal_pattern(season_time)

# ------------------------------------------------------------
# Noise component: random fluctuations
# ------------------------------------------------------------
def white_noise(time, noise_level=1, seed=None):
    rnd = np.random.RandomState(seed)
    return rnd.randn(len(time)) * noise_level

# ------------------------------------------------------------
# Build synthetic dataset
# ------------------------------------------------------------
time = np.arange(4 * 365 + 1)   # 4 years of daily data
baseline, slope, amplitude = 10, 0.05, 40

# Combine baseline + trend + seasonality
series = baseline + trend(time, slope) + seasonality(time, 365, amplitude)

# Add random noise to mimic real-world messiness
series += white_noise(time, noise_level=5, seed=42)

# Visualize the synthetic series
plt.figure(figsize=(8,4))
plot_series(time, series, label="Synthetic Series")
plt.show()

# ------------------------------------------------------------
# Sliding window dataset preparation
# ------------------------------------------------------------
def window_dataset(series, window_size, batch_size=32, shuffle_buffer=1000):
    """
    Convert a 1D time series into (input, label) pairs.
    Each input is a window of length `window_size`,
    and the label is the next value.
    """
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

# Quick sanity check: visualize train vs validation
plt.figure(figsize=(8,4))
plot_series(time_train, X_train, label="Training")
plot_series(time_valid, X_valid, label="Validation")
plt.show()

# ------------------------------------------------------------
# Build Dense Neural Network
# ------------------------------------------------------------
keras.backend.clear_session()
tf.random.set_seed(42); np.random.seed(42)

window_size = 30
train_set = window_dataset(X_train, window_size)
valid_set = window_dataset(X_valid, window_size)

# Model architecture: simple feedforward network
model = keras.models.Sequential([
    keras.layers.Dense(10, activation='relu', input_shape=[window_size]),
    keras.layers.Dense(10, activation='relu'),
    keras.layers.Dense(1)  # single output: next predicted value
])

model.summary()

# Optimizer: SGD with momentum (tiny learning rate for stability)
optimizer = keras.optimizers.SGD(learning_rate=1e-7, momentum=0.9)

# Compile with Huber loss (robust to outliers)
model.compile(loss=keras.losses.Huber(),
              optimizer=optimizer,
              metrics=['mae'])

# Train the model
history = model.fit(train_set, epochs=100)

# ------------------------------------------------------------
# Forecasting
# ------------------------------------------------------------
forecast = []
for t in range(len(series) - window_size):
    # Predict next value for each sliding window
    forecast.append(model.predict(series[t:t+window_size][np.newaxis]))

# Align forecast with validation set
forecast = forecast[split_time-window_size:]
results = np.array(forecast)[:, 0, 0]

# Plot predictions vs actual validation data
plt.figure(figsize=(10,6))
plot_series(time_valid, X_valid, label="Validation")
plot_series(time_valid, results, label="Forecast")
plt.show()

# ------------------------------------------------------------
# Statistical Interpretation: Evaluate Forecast Performance
# ------------------------------------------------------------
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Compute MAE (Mean Absolute Error)
mae = mean_absolute_error(X_valid, results)

# Compute RMSE (Root Mean Squared Error)
rmse = np.sqrt(mean_squared_error(X_valid, results))

print("📊 Forecast Evaluation Metrics")
print(f"Mean Absolute Error (MAE): {mae:.3f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.3f}")

# Optional: visualize error distribution
errors = X_valid - results
plt.figure(figsize=(8,4))
plt.hist(errors, bins=50, edgecolor='k')
plt.title("Error Distribution (Validation - Forecast)")
plt.xlabel("Error Value")
plt.ylabel("Frequency")
plt.show()

# ------------------------------------------------------------
# 📝 Executive-Style Summary
# ------------------------------------------------------------
print("\n============================================================")
print("Executive Summary")
print("============================================================")
print("This project demonstrates an end-to-end workflow for time series forecasting:")
print("1. Synthetic data creation with baseline, trend, seasonality, and noise.")
print("2. Sliding window preparation for supervised learning.")
print("3. Dense neural network training with TensorFlow/Keras.")
print("4. Forecast visualization against validation data.")
print("5. Quantitative evaluation using MAE and RMSE.")
print("\nKey Takeaway: Even a simple dense network can capture short-term dependencies in noisy time series.")
print("This pipeline is reusable for real-world forecasting tasks and highlights both coding and analytical skills.")
print("============================================================")