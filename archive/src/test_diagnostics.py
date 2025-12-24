import pandas as pd
import numpy as np
from src.diagnostics import DriftMonitor

def main():
    print("--- Testing DriftMonitor ---")
    
    # 1. Load Data
    try:
        train_df = pd.read_csv("data/train.csv", index_col=0, parse_dates=True)
        test_df = pd.read_csv("data/test.csv", index_col=0, parse_dates=True)
    except FileNotFoundError:
        print("Data not found, creating synthetic.")
        train_df = pd.DataFrame(np.random.normal(0, 1, (1000, 5)), columns=['f1','f2','f3','f4','f5'])
        test_df = pd.DataFrame(np.random.normal(0, 1, (100, 5)), columns=['f1','f2','f3','f4','f5'])
    
    # 2. Fit
    monitor = DriftMonitor()
    monitor.fit(train_df)
    
    # 3. Check Normal Data (Test Set)
    # Take first row
    row = test_df.iloc[0]
    res = monitor.check_drift(row)
    print(f"\nNormal Row Max Sigma: {res['max_sigma']:.2f}")
    print(f"Is Drifting: {res['is_drifting']}")
    
    # 4. Check Anomaly (Crash Scalar)
    # Synthesize a row with 10 sigma move
    crash_row = row + 10 * train_df.std()
    res_crash = monitor.check_drift(crash_row)
    print(f"\nCrash Row Max Sigma: {res_crash['max_sigma']:.2f}")
    print(f"Is Drifting: {res_crash['is_drifting']}")
    
    # 5. Safety Check
    mult = monitor.get_safety_multiplier(res_crash)
    print(f"Safety Multiplier (Crash): {mult}")
    
    assert mult == 0.0, "Safety multiplier should be 0.0 on crash"
    
if __name__ == "__main__":
    main()
