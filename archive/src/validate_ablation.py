import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from src.trading_env import TradingEnv
from src.risk_shield import RiskShieldEnv
from src.config import Config
import os
import gymnasium as gym

def run_simulation(model_path, df, use_shield=False, label="Sim"):
    env = TradingEnv(df)
    if use_shield:
        env = RiskShieldEnv(env, max_drawdown_limit=0.10)
        
    obs, _ = env.reset()
    pv = [Config.INITIAL_CAPITAL]
    
    terminated = False
    truncated = False
    
    while not terminated and not truncated:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        pv.append(info['portfolio_value'])
        
    return pd.Series(pv, index=df.index if len(pv) == len(df) else df.index[:len(pv)])

def compute_metrics(pv):
    ret = pv.pct_change().dropna()
    ann_ret = ret.mean() * 252
    ann_vol = ret.std() * np.sqrt(252)
    sharpe = (ann_ret - Config.RISK_FREE_RATE) / ann_vol if ann_vol > 0 else 0
    dd = (pv / pv.cummax()) - 1
    max_dd = dd.min()
    return ann_ret, ann_vol, sharpe, max_dd

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/best_risk_aware_agent", help="Path to model")
    args = parser.parse_args()

    df = pd.read_csv("data/test.csv", index_col=0, parse_dates=True)
    model_path = args.model
    model = PPO.load(model_path)
    
    print("Running Ablation Study (Test Data 2021-2023)...")
    
    # 1. No Shield (Ablated)
    pv_ablation = run_simulation(model_path, df, use_shield=False, label="No Shield")
    m_ab = compute_metrics(pv_ablation)
    
    # 2. With Shield (Full System)
    pv_full = run_simulation(model_path, df, use_shield=True, label="With Shield")
    m_full = compute_metrics(pv_full)
    
    print("\n--- Ablation Results ---")
    print(f"Metrics: [Ann Ret, Ann Vol, Sharpe, Max DD]")
    print(f"No Shield:  [{m_ab[0]:.2%}, {m_ab[1]:.2%}, {m_ab[2]:.2f}, {m_ab[3]:.2%}]")
    print(f"With Shield:[{m_full[0]:.2%}, {m_full[1]:.2%}, {m_full[2]:.2f}, {m_full[3]:.2%}]")
    
    # Plot
    os.makedirs("plots/validation", exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(pv_ablation, label=f"No Shield (MDD: {m_ab[3]:.1%})", linestyle='--')
    plt.plot(pv_full, label=f"With Shield (MDD: {m_full[3]:.1%})")
    plt.title("Ablation Study: Drawdown Limit Removal")
    plt.legend()
    plt.grid(True)
    plt.savefig("plots/validation/phase6_ablation.png")
