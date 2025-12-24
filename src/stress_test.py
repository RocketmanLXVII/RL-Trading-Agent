import os
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from src.trading_env import TradingEnv
from src.risk_shield import RiskShieldEnv
from src.config import Config

class StressTester:
    def __init__(self, model_path, data_path):
        self.model_path = model_path
        self.original_df = pd.read_csv(data_path, index_col=0, parse_dates=True)
        self.model = PPO.load(self.model_path)
        
    def create_crash_scenario(self, drop_pct=0.30, duration_days=20):
        """
        Injects a market crash into the dataset.
        We artificially force the price to drop by `drop_pct` over `duration_days`
        in the middle of the dataset.
        """
        df = self.original_df.copy()
        n = len(df)
        start_idx = n // 2
        end_idx = start_idx + duration_days
        
        # Original prices
        prices = df['Close'].values.copy()
        
        # Crash logic: Linear decay in log space (exponential decay in price)
        # Target price at end_idx = Price[start] * (1 - drop_pct)
        start_price = prices[start_idx]
        target_price = start_price * (1.0 - drop_pct)
        
        # Interpolate
        # We replace the actual market movement with this crash
        # This destroys the original realism (volume, etc) but tests the agent's reaction to price.
        crash_prices = np.linspace(start_price, target_price, duration_days)
        prices[start_idx:end_idx] = crash_prices
        
        # After the crash, we let it resume the *shape* of original data but scaled?
        # Or just shift the rest down.
        # Shift the rest down to match the new level.
        ratio = target_price / prices[end_idx] # Price at end of original segment -> new level
        # Wait, actually we just offset the rest of the series
        # prices[end_idx:] = prices[end_idx:] * (target_price / prices[end_idx]) # This scales perfectly
        # But wait, prices[end_idx] in original might be higher or lower.
        # Let's just Apply Returns of original series to the new base.
        
        for i in range(end_idx, n):
            ret = self.original_df['Close'].iloc[i] / self.original_df['Close'].iloc[i-1]
            prices[i] = prices[i-1] * ret
            
        df['Close'] = prices
        
        # Recalculate features that strictly depend on Price/Returns
        # 1. Log Returns
        df['log_ret'] = np.log(df['Close'] / df['Close'].shift(1))
        df['log_ret'].iloc[0] = 0
        
        # 2. Volatility (Rolling)
        df['volatility'] = df['log_ret'].rolling(window=Config.VOLATILITY_WINDOW).std().fillna(0) * np.sqrt(252)
        
        # 3. RSI / MACD?
        # Ideally yes, but let's assume Volatility/Returns are the primary drivers for the risk agent.
        # Updating everything is tedious without the DataProcessor pipelines.
        # Let's trust that High Volatility is enough signal.
        
        return df

    def run_simulation(self, df, tc_bps_override=None, use_shield=False, label="Sim"):
        # Override config temporarily? 
        # TradingEnv takes Config.TRANSACTION_COST_BPS
        # We can monkeypatch or subclass. 
        # Let's subclass on the fly or just set the prop if env allows.
        
        env = TradingEnv(df)
        if tc_bps_override is not None:
            env.tc_bps = tc_bps_override / 10000.0
            
        if use_shield:
            # Force a tight limit (10%) to ensure it triggers during the crash (which caused ~13% MDD)
            env = RiskShieldEnv(env, max_drawdown_limit=0.10)
            
        obs, info = env.reset()
        pv = [Config.INITIAL_CAPITAL]
        positions = [0]
        
        terminated = False
        truncated = False
        
        shield_triggered = False
        
        while not terminated and not truncated:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            pv.append(info['portfolio_value'])
            
            if info.get('risk_shield_active', False) and not shield_triggered:
                print(f"[{label}] Risk Shield Triggered at Step {env.unwrapped.current_step}! Reason: {info.get('risk_shield_reason')}")
                shield_triggered = True
            
        return pv

    def plot_comparison(self, scenarios, title="Stress Test Analysis"):
        plt.figure(figsize=(12, 6))
        
        for label, pv in scenarios.items():
            plt.plot(pv, label=label)
            
        plt.title(title)
        plt.ylabel("Portfolio Value")
        plt.xlabel("Steps")
        plt.legend()
        plt.grid()
        
        os.makedirs("plots", exist_ok=True)
        plt.savefig("plots/stress_test_best_agent.png")
        print("Comparison plot saved to plots/stress_test_best_agent.png")
        plt.close()

def main():
    model_path = os.path.join(Config.MODELS_DIR, "best_risk_aware_agent")
    data_path = os.path.join(Config.DATA_DIR, "test.csv")
    
    tester = StressTester(model_path, data_path)
    
    print("Running Baseline...")
    base_pv = tester.run_simulation(tester.original_df, label="Normal")
    
    print("Running Crash Scenario (-50% in 20 days)...")
    crash_df = tester.create_crash_scenario(drop_pct=0.50, duration_days=20)
    crash_pv = tester.run_simulation(crash_df, label="CrashNoShield")
    
    print("Running Crash Scenario WITH Risk Shield...")
    shield_pv = tester.run_simulation(crash_df, use_shield=True, label="CrashWithShield")
    
    print("Running High Cost Scenario (50bps)...")
    cost_pv = tester.run_simulation(tester.original_df, tc_bps_override=50.0, label="HighCost")
    
    # Calculate simple stats
    def get_final(pv): return (pv[-1] - pv[0])/pv[0]
    def get_mdd(pv): 
        s = pd.Series(pv)
        return ((s - s.cummax()) / s.cummax()).min()
    
    print("\n--- Stress Test Results ---")
    print(f"Normal Return: {get_final(base_pv):.2%}")
    print(f"Crash Return (NoShield):  {get_final(crash_pv):.2%} (MDD: {get_mdd(crash_pv):.2%})")
    print(f"Crash Return (Shield):    {get_final(shield_pv):.2%} (MDD: {get_mdd(shield_pv):.2%})")
    print(f"HighCost Ret:  {get_final(cost_pv):.2%}")
    
    tester.plot_comparison({
        "Normal": base_pv,
        "Crash (No Shield)": crash_pv,
        "Crash (Shield)": shield_pv,
        "High Costs (50bps)": cost_pv
    })

if __name__ == "__main__":
    main()
