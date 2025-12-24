import yfinance as yf
import pandas as pd
import numpy as np
import os
from config import Config

class DataProcessor:
    def __init__(self):
        self.ticker = Config.TICKER
        self.start_date = Config.START_DATE
        self.end_date = Config.END_DATE
        self.interval = Config.INTERVAL
        
    def download_data(self):
        """Downloads historical data from yfinance."""
        print(f"Downloading data for {self.ticker} from {self.start_date} to {self.end_date}...")
        df = yf.download(self.ticker, start=self.start_date, end=self.end_date, interval=self.interval, progress=False)
        
        # Flatten multi-level columns if they exist (yfinance update behavior)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        df.dropna(inplace=True)
        print(f"Downloaded {len(df)} rows.")
        return df

    def add_technical_indicators(self, df):
        """Adds technical indicators and returns (features)."""
        df = df.copy()
        
        # 1. Log Returns
        df['log_ret'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # 2. Rolling Volatility (annualized)
        window = Config.VOLATILITY_WINDOW
        df['volatility'] = df['log_ret'].rolling(window=window).std() * np.sqrt(252)
        
        # 3. RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=Config.RSI_WINDOW).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=Config.RSI_WINDOW).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # 4. MACD
        ema_fast = df['Close'].ewm(span=Config.MACD_FAST, adjust=False).mean()
        ema_slow = df['Close'].ewm(span=Config.MACD_SLOW, adjust=False).mean()
        df['macd'] = ema_fast - ema_slow
        df['macd_signal'] = df['macd'].ewm(span=Config.MACD_SIGNAL, adjust=False).mean()
        
        # 5. ATR (Average True Range) - Volatility measure
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['atr'] = true_range.rolling(14).mean()

        return df

    def clean_data(self, df):
        """Removes NaNs created by rolling windows."""
        initial_len = len(df)
        df.dropna(inplace=True)
        print(f"Dropped {initial_len - len(df)} rows due to NaN (warmup period).")
        return df

    def split_data(self, df):
        """Splits data into Train, Validation, and Test sets strictly by time."""
        n = len(df)
        train_end = int(n * Config.TRAIN_SPLIT)
        val_end = int(n * (Config.TRAIN_SPLIT + Config.VAL_SPLIT))
        
        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()
        
        return train_df, val_df, test_df

    def normalize_data(self, train_df, val_df, test_df):
        """
        Normalizes features based on TRAINING statistics to prevent look-ahead bias.
        We do NOT normalize the target columns or price columns typically used for PnL (Open, High, Low, Close)
        unless they are specific features. here we normalize specific technical features.
        """
        feature_cols = ['log_ret', 'volatility', 'rsi', 'macd', 'macd_signal', 'atr']
        
        # Calculate stats on TRAIN only
        means = train_df[feature_cols].mean()
        stds = train_df[feature_cols].std()
        
        # Apply to all
        # Epsilon to avoid div by zero, though unlikely here
        epsilon = 1e-8
        
        for col in feature_cols:
            train_df[col] = (train_df[col] - means[col]) / (stds[col] + epsilon)
            val_df[col] = (val_df[col] - means[col]) / (stds[col] + epsilon)
            test_df[col] = (test_df[col] - means[col]) / (stds[col] + epsilon)
            
        return train_df, val_df, test_df

def main():
    processor = DataProcessor()
    
    # 1. Download
    df = processor.download_data()
    
    # 2. Features
    df = processor.add_technical_indicators(df)
    
    # 3. Clean
    df = processor.clean_data(df)
    
    # 4. Split
    train, val, test = processor.split_data(df)
    print(f"Split sizes: Train={len(train)}, Val={len(val)}, Test={len(test)}")
    
    # 5. Normalize
    train, val, test = processor.normalize_data(train, val, test)
    
    # 6. Save
    os.makedirs(Config.DATA_DIR, exist_ok=True)
    train.to_csv(os.path.join(Config.DATA_DIR, "train.csv"))
    val.to_csv(os.path.join(Config.DATA_DIR, "validation.csv"))
    test.to_csv(os.path.join(Config.DATA_DIR, "test.csv"))
    print(f"Data saved to {Config.DATA_DIR}")

if __name__ == "__main__":
    main()
