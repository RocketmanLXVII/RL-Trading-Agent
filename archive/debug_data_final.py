import pandas as pd
import numpy as np
from src.config import Config

# Load Data
df = pd.read_csv("data/processed_data.csv", index_col=0, parse_dates=True)
features = Config.FEATURES()

print(f"Features: {features}")

# Split Train/Test
train_start = Config.TRAIN_START()
train_end = Config.TRAIN_END()
test_start = "2018-01-01"
test_end = "2023-12-31"

df_train = df.loc[train_start:train_end]
df_test = df.loc[test_start:test_end]

print(f"Train: {len(df_train)} rows. Test: {len(df_test)} rows.")

# Calculate Stats
train_mean = df_train[features].mean()
train_std = df_train[features].std()

print("\n--- Training Stats ---")
print(train_mean)
print(train_std)

print("\n--- Test Stats ---")
test_mean = df_test[features].mean()
test_std = df_test[features].std()
print(test_mean)

print("\n--- Z-Scores (Test Mean vs Train Dst) ---")
z = (test_mean - train_mean) / train_std
print(z)

print("\n--- Max Single Row Z-Score in Test ---")
# Check max sigma per feature across all test rows
max_z_per_feat = ((df_test[features] - train_mean) / train_std).abs().max()
print(max_z_per_feat)
