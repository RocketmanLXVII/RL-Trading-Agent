import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from stable_baselines3 import PPO
from src.trading_env import TradingEnv
from src.config import Config
import os
import gymnasium as gym

def run_simulation(model_path, data_components):
    # Load Data
    dfs = []
    for p in data_components:
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        dfs.append(df)
    
    full_df = pd.concat(dfs).sort_index()
    full_df = full_df[~full_df.index.duplicated(keep='first')]
    
    # Run
    env = TradingEnv(full_df)
    model = PPO.load(model_path)
    obs, _ = env.reset()
    
    exposures = []
    regimes = []
    
    terminated = False
    truncated = False
    
    while not terminated and not truncated:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        
        # Exposure
        price = full_df.iloc[env.current_step-1]['Close']
        exp = (env.position * price) / info['portfolio_value']
        exposures.append(exp)
        regimes.append(full_df.iloc[env.current_step-1]['regime'])
        
    # Align
    # Env steps 0 to N-1
    # Exposures N-1 items
    aligned_idx = full_df.index[1:] if len(exposures) == len(full_df)-1 else full_df.index[-len(exposures):]
    
    res_df = pd.DataFrame({
        'Exposure': exposures,
        'Regime': regimes,
        'Close': full_df.loc[aligned_idx, 'Close'],
        'RegimeLabel': [ {0:'Bull',1:'Bear',2:'Volatile'}[r] for r in regimes ]
    }, index=aligned_idx)
    
    # Calc Forward Returns
    res_df['FwdRet_1d'] = res_df['Close'].pct_change().shift(-1) # t to t+1
    res_df['FwdRet_5d'] = res_df['Close'].pct_change(5).shift(-5)
    res_df['FwdRet_20d'] = res_df['Close'].pct_change(20).shift(-20)
    
    return res_df

def plot_behavior(df):
    os.makedirs("plots/validation", exist_ok=True)
    
    # 1. Exposure by Regime (Boxplot)
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='RegimeLabel', y='Exposure', data=df, order=['Bull', 'Bear', 'Volatile'])
    plt.title("Exposure Distribution by Regime")
    plt.ylabel("Exposure (Position * Price / Equity)")
    plt.grid(True, alpha=0.3)
    plt.savefig("plots/validation/phase4_exposure_regime.png")
    
    # 2. Exposure vs Forward Return (Scatter)
    df_sample = df.sample(min(2000, len(df)))
    
    plt.figure(figsize=(10, 6))
    sns.regplot(x='Exposure', y='FwdRet_5d', data=df_sample, scatter_kws={'alpha':0.3}, line_kws={'color':'red'})
    plt.title("Agent Exposure vs 5-Day Forward Return")
    plt.grid(True)
    plt.savefig("plots/validation/phase4_exposure_scatter.png")
    
    # Correlation
    corr = df[['Exposure', 'FwdRet_1d', 'FwdRet_5d', 'FwdRet_20d']].corr().iloc[0, 1:]
    print("\n--- Correlation Analysis ---")
    print(corr)
    
    # 3. Exposure during Drawdowns
    # Compute DD
    df['Peak'] = df['Close'].cummax()
    df['DD'] = (df['Close'] - df['Peak']) / df['Peak']
    
    # Bin DD
    df['DD_Bin'] = pd.cut(df['DD'], bins=[-1.0, -0.20, -0.10, -0.05, 0.0], labels=['Deep (-20%+)', 'Severe (-10%)', 'Moderate (-5%)', 'Normal'])
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='DD_Bin', y='Exposure', data=df)
    plt.title("Average Exposure during Market Drawdowns")
    plt.savefig("plots/validation/phase4_exposure_drawdowns.png")
    
    # --- NEW: Feature Attribution ---
    # Plot Exposure vs Key New Features
    new_features = ['trend_z', 'trend_align', 'vol_velocity', 'mkt_dd'] 
    # Check if they exist
    existing_feats = [f for f in new_features if f in df.columns]
    
    if existing_feats:
        plt.figure(figsize=(15, 10))
        for i, feat in enumerate(existing_feats):
            plt.subplot(2, 2, i+1)
            # Scatter with transparency
            plt.scatter(df[feat], df['Exposure'], alpha=0.1, s=10)
            
            # Overlay Binned Mean
            # Bin the feature
            df['bin'] = pd.qcut(df[feat], q=10, duplicates='drop')
            binned = df.groupby('bin', observed=True)['Exposure'].mean()
            # Plot binned mean
            # Midpoints of bins
            mids = [i.mid for i in binned.index]
            plt.plot(mids, binned.values, color='red', linewidth=2, marker='o', label='Mean Exp')
            
            plt.xlabel(feat)
            plt.ylabel("Agent Exposure")
            plt.title(f"Exposure vs {feat}")
            plt.grid(True)
            plt.legend()
            
        plt.tight_layout()
        plt.savefig("plots/validation/phase4_feature_attribution.png")
        print("Saved feature attribution plot to plots/validation/phase4_feature_attribution.png")

import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/best_risk_aware_agent", help="Path to model")
    args = parser.parse_args()
    
    data_components = [
        "data/train.csv",
        "data/validation.csv",
        "data/test.csv"
    ]
    df = run_simulation(args.model, data_components)
    plot_behavior(df)

if __name__ == "__main__":
    main()
