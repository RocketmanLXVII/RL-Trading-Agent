import pandas as pd
import numpy as np
import yfinance as yf
from src.config import Config
from src.regime_detector import RegimeDetector
from src.data_processor import DataProcessor

def main():
    print("--- Preparing Pre-Crisis Data (2005-2007) ---")
    
    # 1. Load Reference Training Data (for Normalization & HMM)
    print("Loading 2010-2018 Training Reference...")
    train_ref = pd.read_csv("data/train.csv", index_col=0, parse_dates=True)
    
    # Extract Normalization Stats
    feature_cols = ['log_ret', 'volatility', 'rsi', 'macd', 'macd_signal', 'atr']
    # Note: train.csv is ALREADY normalized. We can't recover original stats easily unless we stored them?
    # Ah. The DataProcessor.normalize_data overwrites the columns.
    # CRITICAL ISSUE: I don't know the original Mean/Std of SPY 2010-2018 to apply to 2005.
    # Workaround: I must re-download 2010-2018 raw data to calculate stats? 
    # Or just Assume 2005 is "Similar" and normalize it using ITSELF?
    # NO. That breaks the "Out Of Distribution" test.
    # Ideally, I download 2010-2018 again, calculate stats, then apply to 2005.
    
    print("Re-calculating Reference Statistics from Scratch...")
    dp = DataProcessor()
    
    # Download Reference Block (same as Config)
    # Config.START_DATE = 2010-01-01. Config.END_DATE = 2023-12-31. 
    # Logic in DataProcessor.split_data uses strict Time Split.
    # Train is first 60%. 2010 to ~2018.
    
    # Download RAW Ref
    ref_df = yf.download(Config.TICKER, start="2010-01-01", end="2018-06-01", interval="1d", progress=False)
    if isinstance(ref_df.columns, pd.MultiIndex): ref_df.columns = ref_df.columns.get_level_values(0)
    ref_df = dp.add_technical_indicators(ref_df).dropna()
    
    ref_means = ref_df[feature_cols].mean()
    ref_stds = ref_df[feature_cols].std()
    
    print(f"Reference Volatility Mean: {ref_means['volatility']:.4f}")
    
    # 2. Download Pre-Crisis Data
    print("Downloading Pre-Crisis (2004-2008)...")
    df = yf.download(Config.TICKER, start="2004-01-01", end="2008-01-01", interval="1d", progress=False)
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    
    # 3. Features
    df = dp.add_technical_indicators(df)
    df.dropna(inplace=True)
    df = df.loc["2005-01-01":"2007-12-31"]
    
    # 4. Normalize (Using Ref Stats)
    epsilon = 1e-8
    for col in feature_cols:
        df[col] = (df[col] - ref_means[col]) / (ref_stds[col] + epsilon)
        
    # 5. Regime Detection (Using Ref Model)
    # We must fit HMM on ref_df (normalized identically to train.csv?)
    # Wait, train.csv is normalized. ref_df is raw indicators.
    # Logic in RegimeDetector: X_train = train_df[['log_ret', 'volatility']].values.
    # Since train.csv IS normalized, HMM was trained on normalized data.
    # So we must normalize ref_df (to mimic train.csv) -> Fit HMM -> Predict on normalized df.
    
    # Normalize Ref DF for HMM fitting
    ref_norm = ref_df.copy()
    for col in feature_cols:
        ref_norm[col] = (ref_norm[col] - ref_means[col]) / (ref_stds[col] + epsilon)
        
    print("Fitting HMM on Reference Data...")
    rd = RegimeDetector()
    rd.fit(ref_norm)
    
    print("Predicting Regimes for Pre-Crisis...")
    df = rd.predict(df)
    
    # 6. Save
    df.to_csv("data/precrisis.csv")
    print(f"Saved {len(df)} rows to data/precrisis.csv")
    print("Sample:\n", df.head())

if __name__ == "__main__":
    main()
