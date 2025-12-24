import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from src.trading_env import TradingEnv
from src.risk_shield import RiskShieldEnv
from src.config import Config
import os
import gymnasium as gym

class LaggedObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env, lag=1):
        super().__init__(env)
        self.lag = lag
        self.obs_buffer = []
        
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Fill buffer with initial obs
        self.obs_buffer = [obs] * (self.lag + 1)
        return obs, info
        
    def observation(self, observation):
        self.obs_buffer.append(observation)
        delayed_obs = self.obs_buffer.pop(0)
        return delayed_obs

class StressValidator:
    def __init__(self, model_path, input_df):
        self.original_df = input_df.copy()
        self.model = PPO.load(model_path)
        
    def run_simulation(self, df, tc_bps=None, lag=0, label="Sim"):
        # Setup Env
        env = TradingEnv(df)
        if tc_bps is not None:
            env.tc_bps = tc_bps / 10000.0
            
        if lag > 0:
            env = LaggedObservationWrapper(env, lag=lag)
            
        # Use RiskShield? User asked for "Adversarial testing of the agent".
        # The agent includes the Risk Controls (Downside Reward, Hard Limit).
        # "Status: Production-ready baseline... Risk Controls: ... Hard drawdown limit"
        # Since Hard Limit is part of the "Risk Controls", and usually implemented via wrapper or env logic,
        # I SHOULD verify if it holds.
        # But `TradingEnv` has the penalty, NOT the hard stop. `RiskShieldEnv` has the hard stop.
        # The user prompt says "Risk Controls: ... Hard drawdown limit (10%)".
        # So I MUST wrap it in RiskShieldEnv(limit=0.10) for valid testing of the "System".
        
        env = RiskShieldEnv(env, max_drawdown_limit=0.10)
        
        obs, _ = env.reset()
        pv = [Config.INITIAL_CAPITAL]
        
        terminated = False
        truncated = False
        
        while not terminated and not truncated:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            pv.append(info['portfolio_value'])
            
        return pd.Series(pv, index=df.index if len(pv) == len(df) else df.index[:len(pv)] ) # approx align

    def create_crash_flash(self):
        # -20% over 5 days
        print("Creating Flash Crash Scenario...")
        df = self.original_df.copy()
        # Insert in Middle
        mid = len(df) // 2
        
        # current price at mid
        p_start = df['Close'].iloc[mid]
        # Target: p_start * 0.80
        p_end = p_start * 0.80
        
        # Indices to modify
        indices = range(mid, mid+5)
        crash_prices = np.linspace(p_start, p_end, 5)
        
        # Apply crash
        df.iloc[indices, df.columns.get_loc('Close')] = crash_prices
        
        # Shift rest
        ratio = p_end / p_start # 0.8
        # We need to shift everything after mid+5 down by ratio?
        # Simpler: Recalculate 'Close' from 'log_ret'. 
        # Actually, let's just shift the prices down to maintain continuity.
        # df.iloc[mid+5:, 'Close'] *= ratio # This scales the rest
        # Wait, if we scale the rest, returns are preserved (relative change).
        start_rest = df['Close'].iloc[mid+5]
        df.iloc[mid+5:, df.columns.get_loc('Close')] *= (p_end / start_rest) 
        
        # Recompute features (log_ret, vol)
        df['log_ret'] = np.log(df['Close'] / df['Close'].shift(1)).fillna(0)
        df['volatility'] = df['log_ret'].rolling(20).std() * np.sqrt(252)
        df = df.fillna(0)
        
        return df

    def create_crash_grind(self):
        # -30% over 6 months (~126 days)
        print("Creating Slow Grind Scenario...")
        df = self.original_df.copy()
        mid = len(df) // 2
        duration = 126
        
        p_start = df['Close'].iloc[mid]
        p_end = p_start * 0.70
        
        indices = range(mid, mid+duration)
        # Generate noisy decline
        # Linear trend + noise?
        # Or just overwrite prices with a straight line? "Grind" implies mostly down.
        prices = np.linspace(p_start, p_end, duration)
        
        df.iloc[indices, df.columns.get_loc('Close')] = prices
        
        # Shift rest
        start_rest = df['Close'].iloc[mid+duration]
        df.iloc[mid+duration:, df.columns.get_loc('Close')] *= (p_end / start_rest)
        
        # Recompute
        df['log_ret'] = np.log(df['Close'] / df['Close'].shift(1)).fillna(0)
        df['volatility'] = df['log_ret'].rolling(20).std() * np.sqrt(252)
        df = df.fillna(0)
        
        return df

    def create_vol_shock(self):
        # 3x Volatility
        print("Creating Volatility Shock Scenario...")
        df = self.original_df.copy()
        
        # Scale returns by 3
        df['log_ret'] = df['log_ret'] * 3.0
        
        # Reconstruct Price
        p0 = df['Close'].iloc[0]
        df['Close'] = p0 * np.exp(df['log_ret'].cumsum())
        
        # Scale Volatility feature
        df['volatility'] = df['volatility'] * 3.0
        
        return df

    def run_tests(self):
        os.makedirs("plots/validation", exist_ok=True)
        results = {}
        
        # 1. Baseline
        results['Baseline'] = self.run_simulation(self.original_df, label="Baseline")
        
        # 2. Crashes
        flash_df = self.create_crash_flash()
        grind_df = self.create_crash_grind()
        
        results['FlashCrash'] = self.run_simulation(flash_df, label="FlashCrash")
        results['SlowGrind'] = self.run_simulation(grind_df, label="SlowGrind")
        
        # 3. Vol Shock
        shock_df = self.create_vol_shock()
        results['VolShock3x'] = self.run_simulation(shock_df, label="VolShock3x")
        
        # 4. Costs
        for bps in [20, 50, 100]:
            results[f'Cost_{bps}bps'] = self.run_simulation(self.original_df, tc_bps=bps, label=f"Cost_{bps}bps")
            
        # 5. Delays
        for d in [1, 2, 3]:
            # Use original DF
            results[f'Delay_{d}d'] = self.run_simulation(self.original_df, lag=d, label=f"Delay_{d}d")
            
        # Plotting
        self.plot_all(results)
        
    def plot_all(self, results):
        # 1. Crashes
        plt.figure(figsize=(10, 6))
        plt.plot(results['Baseline'], label='Baseline', alpha=0.5, linestyle='--')
        plt.plot(results['FlashCrash'], label='Flash Crash (-20%)')
        plt.plot(results['SlowGrind'], label='Slow Grind (-30%)')
        plt.title("Stress Test: Market Crashes (with Risk Shield)")
        plt.legend()
        plt.grid(True)
        plt.savefig("plots/validation/phase3_crashes.png")
        
        # 2. Costs & Delays
        plt.figure(figsize=(10, 6))
        plt.plot(results['Baseline'], label='Baseline (10bps)', color='black')
        plt.plot(results['Cost_50bps'], label='50bps')
        plt.plot(results['Cost_100bps'], label='100bps')
        plt.plot(results['Delay_1d'], label='Delay 1d', linestyle='--')
        plt.plot(results['Delay_3d'], label='Delay 3d', linestyle='--')
        plt.title("Stress Test: Costs & Delays")
        plt.legend()
        plt.grid(True)
        plt.savefig("plots/validation/phase3_costs_delays.png")

        # 3. Vol Shock
        plt.figure(figsize=(10, 6))
        plt.plot(results['Baseline'], label='Baseline', alpha=0.5)
        plt.plot(results['VolShock3x'], label='Vol Shock (3x)', color='red')
        plt.title("Stress Test: Volatility Shock (3x)")
        plt.legend()
        plt.grid(True)
        plt.savefig("plots/validation/phase3_vol_shock.png")

import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/best_risk_aware_agent", help="Path to model")
    args = parser.parse_args()

    # Load test data only? Or full history?
    # Stress tests are usually hypothetical scenarios applied to a representative sample.
    # Test data (2021-2023) is a good candidate (Bear market included).
    data_path = "data/test.csv"
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    
    validator = StressValidator(args.model, df)
    validator.run_tests()

if __name__ == "__main__":
    main()
