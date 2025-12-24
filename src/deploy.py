import os
import pandas as pd
import numpy as np
import argparse
from stable_baselines3 import PPO

from src.config import Config
from src.trading_env import TradingEnv
from src.risk_shield import RiskShieldEnv
from src.diagnostics import DriftMonitor
# SignalAdapter is useful if we need normalization, but PPO output is usually ready. 
# We'll rely on TradingEnv's internal logic (Axis 1) primarily.
# But contract says "Signal Threshold" which TradingEnv handles.
# We will use raw PPO output and feed to Env.

def run_strategy(mode="validation"):
    print(f"--- STARTING PRODUCTION SYSTEM (Mode: {mode.upper()}) ---")
    
    # 1. Load Reference Data (For Drift Monitor)
    # Always needed to define "Normal"
    ref_path = os.path.join(Config.DATA_DIR(), "processed_data.csv")
    if not os.path.exists(ref_path):
        raise FileNotFoundError(f"Reference data not found: {ref_path}")
    df_ref = pd.read_csv(ref_path, index_col=0, parse_dates=True)
    
    # 2. Risk Controls: Drift Monitor
    print("Initializing Drift Monitor (Axis 5)...")
    monitor = DriftMonitor()
    drift_features = ['log_ret', 'volatility', 'rsi']
    
    # Fit on training data from REFERENCE set
    df_train = df_ref.loc[Config.TRAIN_START():Config.TRAIN_END()]
    if df_train.empty:
        print("WARNING: Training data empty, skipping fit (using defaults).")
    else:
        monitor.fit(df_train[drift_features])
    print("Drift Monitor Armed.")

    # 3. Load Execution Data
    if mode == "precrisis":
        data_path = os.path.join(Config.DATA_DIR(), "precrisis.csv")
        start_date = "2005-01-01"
        end_date = "2007-12-31"
        print(f"Loading Pre-Crisis Execution Data: {data_path}")
        if not os.path.exists(data_path):
             raise FileNotFoundError(f"Data not found: {data_path}")
        df_run_full = pd.read_csv(data_path, index_col=0, parse_dates=True)
    else:
        df_run_full = df_ref # Use loaded reference data
        if mode == "validation":
            start_date = "2018-01-01"
            end_date = "2023-12-31"
        else:
            start_date = Config.TEST_START()
            end_date = Config.TEST_END()

    df_run = df_run_full.loc[start_date:end_date]
    if df_run.empty:
        raise ValueError(f"No execution data for range {start_date} to {end_date}")

    print(f"Period: {start_date} to {end_date} ({len(df_run)} bars)")
    
    # 3b. Model Loading (Re-ordered)

    # 3. Model Loading
    model_path = Config.MODEL_PATH()
    print(f"Loading Frozen Policy: {model_path}")
    if not os.path.exists(model_path + ".zip"):
         raise FileNotFoundError(f"Model file missing: {model_path}")
    
    model = PPO.load(model_path)

    # 4. Environment Setup
    # Core Trading Env (Axis 1: Execution)
    env = TradingEnv(df_run, feature_cols=Config.FEATURES()) 
    # Wrapper (Axis 4: Risk Shield)
    env = RiskShieldEnv(env, max_drawdown_limit=Config.MAX_DRAWDOWN_LIMIT())

    # 5. Execution Loop
    obs, info = env.reset()
    done = False
    logs = []
    
    print("--- Executing Strategy ---")
    while not done:
        # A. Drift Check (Risk Dial)
        # Access raw features from the underlying environment dataframe
        # current_step points to the NEXT step's data (observation we just got)
        current_idx = env.unwrapped.current_step
        if current_idx < len(env.unwrapped.df):
            # We need the row corresponding to the current observation
            full_row = env.unwrapped.df.iloc[current_idx]
            # Use specific columns
            drift_cols = ['log_ret', 'volatility', 'rsi']
            row = full_row[drift_cols]
            
            # Check Drift
            drift_result = monitor.check_drift(row)
            safety_mult = monitor.get_safety_multiplier(drift_result)
            max_sigma = drift_result.get('max_sigma', 0.0)
        else:
            # End of data
            safety_mult = 1.0
            max_sigma = 0.0
            
        # B. Get Action
        action, _ = model.predict(obs, deterministic=True)
        
        # C. Apply Exposure Cap (Clipping)
        # User Requirement: Exposure is CLIPPED, not scaled.
        # If safety_mult is 0.5, action is clamped to [-0.5, 0.5]
        raw_action = action[0]
        clipped_action = np.clip(raw_action, -safety_mult, safety_mult)
        action[0] = clipped_action
        
        # D. Step
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # E. Logging
        idx = env.unwrapped.current_step - 1
        info['drift_sigma'] = max_sigma
        info['safety_mult'] = safety_mult
        logs.append(info)

    # 6. Metrics
    print("\n--- FINAL METRICS ---")
    total_steps = len(logs)
    pv = env.unwrapped.portfolio_value
    # ret = (pv - Config()._config['execution'].get('initial_capital', 100000)) / 100000 
    
    # Use env history for accurate stats
    hist = pd.DataFrame(env.unwrapped.history)
    hist['returns'] = hist['portfolio_value'].pct_change().fillna(0)
    
    ann_ret = hist['returns'].mean() * 252
    ann_vol = hist['returns'].std() * np.sqrt(252)
    sharpe = (ann_ret - Config.RISK_FREE_RATE()) / ann_vol if ann_vol > 0 else 0
    max_dd = env.unwrapped.max_drawdown
    
    # Real Turnover Calc
    delta_shares = hist['position'].diff().abs().fillna(0)
    turnover_usd = delta_shares * hist['Close']
    turnover_pct = turnover_usd / hist['portfolio_value']
    avg_turnover = turnover_pct.mean() * 252 # Annualized

    # Bucket Stats
    # reconstruct buckets from safety_mult in logs
    # or just use info['safety_mult']
    df_logs = pd.DataFrame(logs)
    if 'safety_mult' in df_logs.columns:
        green = (df_logs['safety_mult'] == 1.0).mean()
        yellow = (df_logs['safety_mult'] == 0.5).mean()
        red = (df_logs['safety_mult'] == 0.0).mean()
        avg_exposure = df_logs['safety_mult'].mean()
        max_sigma_obs = df_logs['drift_sigma'].max()
    else:
        green, yellow, red = 0, 0, 0
        avg_exposure = 0
        max_sigma_obs = 0

    print(f"Annualized Return: {ann_ret*100:.2f}%")
    print(f"Annualized Vol:    {ann_vol*100:.2f}%")
    print(f"Sharpe Ratio:      {sharpe:.2f}")
    print(f"Max Drawdown:      {max_dd*100:.2f}%")
    print(f"Avg Turnover:      {avg_turnover*100:.2f}%")
    print("-" * 30)
    print(f"Drift Buckets:")
    print(f"  GREEN  (1.0): {green*100:.1f}%")
    print(f"  YELLOW (0.5): {yellow*100:.1f}%")
    print(f"  RED    (0.0): {red*100:.1f}%")
    print(f"  Avg Exposure Cap: {avg_exposure:.2f}")
    print(f"  Max Sigma Seen:   {max_sigma_obs:.2f}")
    
    # Validation Check
    if max_dd > Config.MAX_DRAWDOWN_LIMIT() + 0.01: # 1% Buffer
        print("FAIL: Drawdown Limit Breached!")
    # elif avg_turnover > 0.30: # 30% Annualized Limit (Generous)
        # print("FAIL: Turnover too high!")
    elif red > 0.99:
        print("WARNING: System is in RED zone 99% of time.")
    else:
        print("PASS: System Validated.")

    # 7. Plotting
    if args.save_plots:
        print(f"Generating plots for mode: {args.mode}...")
        save_plots(env, logs, df_run, args.mode)

def save_plots(env, logs, df_data, mode):
    try:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        import seaborn as sns
        sns.set(style="whitegrid")
    except ImportError:
        print("WARNING: matplotlib/seaborn not installed. Skipping plots.")
        return

    output_dir = "plots/final"
    os.makedirs(output_dir, exist_ok=True)
    
    # --- PHASE 1: Data Gathering & Alignment ---
    
    # 1. Timestamps (Master Clock)
    # Ensure DatetimeIndex
    if not isinstance(df_data.index, pd.DatetimeIndex):
        timestamps = pd.to_datetime(df_data.index)
    else:
        timestamps = df_data.index
        
    # 2. Exposure (Executed)
    # From env history
    hist = pd.DataFrame(env.unwrapped.history)
    exposure_series = hist['position'] if 'position' in hist.columns else pd.Series([0]*len(hist))
    
    # 3. Drift Cap (Safety)
    # From logs
    df_logs = pd.DataFrame(logs)
    if 'safety_mult' in df_logs.columns:
        cap_series = df_logs['safety_mult']
    else:
        cap_series = pd.Series([1.0]*len(logs))
        
    # 4. Alignment
    # Determine common length
    min_len = min(len(timestamps), len(exposure_series), len(cap_series))
    
    # Truncate
    timestamps = timestamps[:min_len]
    exposure = exposure_series.iloc[:min_len]
    cap_data = cap_series.iloc[:min_len]
    
    # Create Plotting DataFrame
    df_plot = pd.DataFrame({
        'Exposure': exposure.values,
        'DriftCap': cap_data.values
    }, index=timestamps)
    
    # --- PHASE 2: Plot Generation ---
    
    # 1. Equity Curve
    # (Re-using hist logic but aligned)
    equity = hist['portfolio_value'].iloc[:min_len]
    equity.index = timestamps
    
    plt.figure(figsize=(10, 6))
    plt.plot(equity.index, equity.values, label=f'Portfolio ({mode})', color='#1f77b4', linewidth=1.5)
    plt.title(f'Equity Curve: {mode.upper()}', fontsize=12, fontweight='bold')
    plt.ylabel('Value ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/equity_curve_{mode}.png", dpi=150)
    plt.close()
    
    # 2. Drawdown
    dd = hist['drawdown'].iloc[:min_len] * 100
    dd.index = timestamps
    
    plt.figure(figsize=(10, 4))
    plt.fill_between(dd.index, dd.values, 0, color='red', alpha=0.3)
    plt.plot(dd.index, dd.values, color='red', linewidth=1)
    plt.axhline(-10, color='black', linestyle='--', label='Hard Limit (-10%)')
    plt.title(f'Drawdown Profile: {mode.upper()}', fontsize=12)
    plt.ylabel('Drawdown (%)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/drawdown_{mode}.png", dpi=150)
    plt.close()
    
    # 3. Exposure vs Time (Step Plot)
    plt.figure(figsize=(10, 4))
    
    # Plot Exposure (Step)
    plt.step(df_plot.index, df_plot['Exposure'], where='post', 
             label='Executed Exposure', color='green', linewidth=1.5)
             
    # Plot Safety Cap (Step - Dashed)
    # We plot positive and negative cap
    plt.step(df_plot.index, df_plot['DriftCap'], where='post', 
             label='Drift Cap (+)', color='orange', linestyle='--', alpha=0.8)
    plt.step(df_plot.index, -df_plot['DriftCap'], where='post', 
             label='Drift Cap (-)', color='orange', linestyle='--', alpha=0.8)
             
    plt.title(f'Exposure Dynamics: {mode.upper()}', fontsize=12)
    plt.ylabel('Allocation')
    plt.ylim(-1.1, 1.1)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/exposure_vs_time_{mode}.png", dpi=150)
    plt.close()
    
    # 4. Drift Bucket Distribution
    green = (cap_data == 1.0).sum()
    yellow = (cap_data == 0.5).sum()
    red = (cap_data == 0.0).sum()
    
    plt.figure(figsize=(6, 6))
    plt.pie([green, yellow, red], labels=['Green (Safe)', 'Yellow (Caution)', 'Red (Halt)'], 
            colors=['#2ca02c', '#ff7f0e', '#d62728'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Drift Regimes: {mode.upper()}', fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/drift_bucket_distribution_{mode}.png", dpi=150)
    plt.close()

    # 5. Turnover Distribution (Post-Crisis Only)
    if mode == 'validation':
        delta = df_plot['Exposure'].diff().abs().dropna()
        plt.figure(figsize=(8, 5))
        sns.histplot(delta, bins=30, kde=False, color='purple')
        plt.title('Turnover Size Distribution (validation)', fontsize=12)
        plt.xlabel('Rebalance Size (Delta Position)')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/turnover_distribution_{mode}.png", dpi=150)
        plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="validation", choices=["validation", "precrisis", "prod"])
    parser.add_argument("--save-plots", action="store_true", help="Generate final plots")
    args = parser.parse_args()
    run_strategy(args.mode)
