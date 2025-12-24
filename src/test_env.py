import gymnasium as gym
import pandas as pd
import numpy as np
import os
from src.trading_env import TradingEnv
from src.config import Config

def test_sanity():
    print("Loading validaton data...")
    val_path = os.path.join(Config.DATA_DIR, "validation.csv")
    df = pd.read_csv(val_path)
    
    # Feature columns: everything except OHLCV+Date
    # Note: 'regime' is in there now, which is good.
    print(f"Columns: {df.columns.tolist()}")
    
    print("Initializing Environment...")
    env = TradingEnv(df)
    
    # Check Observation Space
    obs, info = env.reset()
    print(f"Observation Shape: {obs.shape}")
    print(f"Expected Feature Dim: {len(env.feature_cols) + 4}")
    assert obs.shape[0] == len(env.feature_cols) + 4, "Observation shape mismatch"
    
    # Check Step with Random Actions
    print("\nRunning random actions loop...")
    terminated = False
    truncated = False
    total_reward = 0.0
    steps = 0
    
    while not terminated and not truncated:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        
        if steps % 100 == 0:
            vol = info.get('volatility', 0)
            cvar = info.get('cvar', 0)
            comps = info.get("reward_components", {})
            r_ret = comps.get("return", 0)
            r_vol = comps.get("vol_penalty", 0)
            r_dd = comps.get("dd_penalty", 0)
            
            print(f"Step {steps}: Val={info['portfolio_value']:.2f}, DD={info['drawdown']:.4f}")
            print(f"   Reward={reward:.4f} (Ret={r_ret:.4f} - VolPen={r_vol:.4f} - DDPen={r_dd:.4f})")
            print(f"   Risk State: Vol={vol:.4f}, CVaR={cvar:.4f}")
            
    print(f"\nEpisode finished after {steps} steps.")
    print(f"Final Portfolio Value: {info['portfolio_value']:.2f}")
    print(f"Max Drawdown: {info['max_drawdown']:.4f}")
    
    # Check if transaction costs are working (roughly)
    # If we just hold cash (action=0), value should be constant (approx 100k)
    print("\nRunning CASH HOLD test...")
    env.reset()
    terminated = False
    while not terminated:
        obs, reward, terminated, truncated, info = env.step(np.array([0.0])) # Hold Cash
        
    final_val = info['portfolio_value']
    print(f"Cash Hold Final Value: {final_val:.2f}")
    assert abs(final_val - Config.INITIAL_CAPITAL) < 1.0, "Cash hold should preserve capital (minus potentially tiny float errors or if logic is wrong)"
    
    print("Sanity Check Passed!")

if __name__ == "__main__":
    test_sanity()
