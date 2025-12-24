import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from src.trading_env import TradingEnv
from src.config import Config

class Evaluator:
    def __init__(self, model_path, test_data_path):
        self.model_path = model_path
        self.df = pd.read_csv(test_data_path, index_col=0, parse_dates=True)
        # Ensure Date index 
        self.df.index = pd.to_datetime(self.df.index)
        self.model = PPO.load(self.model_path)
        
    def run_agent(self):
        env = TradingEnv(self.df)
        obs, info = env.reset()
        pv = [Config.INITIAL_CAPITAL]
        positions = []
        
        terminated = False
        truncated = False
        
        while not terminated and not truncated:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            pv.append(info['portfolio_value'])
            
            # Reconstruct position from info or action?
            # Info only has current position in shares.
            # Let's trust env info.
            # Exposure = (Position * Price) / PV
            current_price = self.df.iloc[env.current_step-1]['Close'] # Step is already +1
            exposure = (env.position * current_price) / info['portfolio_value']
            positions.append(exposure)
            
        # PV has N+1 items (Init + N steps).
        # DF Index has N items (Step 0 to N-1).
        # We should probably strip the initial capital from PV to match size
        # Or attach the first date - 1. 
        # Simpler: just match length.
        
        # Robust Length Matching
        # PV has Init + N steps -> N+1 items. Positions has N steps -> N items.
        # But loop might produce N items.
        # Let's adjust Index to match the generated data length.
        
        # Generated lengths
        len_pos = len(positions)
        # Use the first N dates (or last N dates?). Since we start at t=0, first N dates match actions?
        # TradingEnv actions happen at t=0..N-1.
        
        # Match index to positions length
        idx = self.df.index[:len_pos]
        
        pos_series = pd.Series(positions, index=idx)
        # PV has one more (initial). We align pv[1:] to positions?
        # pv[0] is init. pv[len_pos] is final.
        # pv length is usually len_pos + 1.
        
        pv_series = pd.Series(pv[-len_pos:], index=idx)
        
        return pv_series, pos_series

    def run_benchmark_bh(self):
        # Buy & Hold SPY
        initial_price = self.df.iloc[0]['Close']
        shares = Config.INITIAL_CAPITAL / initial_price
        pv = self.df['Close'] * shares
        return pv

    def run_benchmark_vol_matched(self, agent_vol):
        # Target same vol as agent.
        # Benchmark Vol (SPY)
        spy_returns = self.df['Close'].pct_change().fillna(0)
        spy_vol = spy_returns.std() * np.sqrt(252)
        
        # Leverage Factor k = AgentVol / SPYVol
        # k * SPY + (1-k) * Cash
        k = agent_vol / spy_vol
        
        # Sim:
        # P_t = P_{t-1} * (1 + k*r_spy + (1-k)*r_cash)
        # Note: r_cash = RiskFreeRate / 252
        
        r_cash = Config.RISK_FREE_RATE / 252.0
        
        pvs = [Config.INITIAL_CAPITAL]
        for r_spy in spy_returns.iloc[1:]: # Skip first NaN
            prev = pvs[-1]
            r_day = k * r_spy + (1-k) * r_cash
            curr = prev * (1 + r_day)
            pvs.append(curr)
            
        return pd.Series(pvs, index=self.df.index), k

    def compute_metrics(self, pv):
        returns = pv.pct_change().dropna()
        
        total_ret = (pv.iloc[-1] - pv.iloc[0]) / pv.iloc[0]
        mean_ret = returns.mean() * 252
        vol = returns.std() * np.sqrt(252)
        sharpe = (mean_ret - Config.RISK_FREE_RATE) / vol if vol > 0 else 0
        
        dd = (pv / pv.cummax()) - 1
        max_dd = dd.min()
        calmar = mean_ret / abs(max_dd) if max_dd != 0 else 0
        
        # Sortino
        neg_ret = returns[returns < 0]
        down_std = neg_ret.std() * np.sqrt(252)
        sortino = (mean_ret - Config.RISK_FREE_RATE) / down_std if down_std > 0 else 0
        
        # CVaR 95
        cvar95 = returns[returns <= returns.quantile(0.05)].mean()
        
        return {
            "Total Ret": total_ret,
            "Ann Ret": mean_ret,
            "Ann Vol": vol,
            "Sharpe": sharpe,
            "Sortino": sortino,
            "Max DD": max_dd,
            "Calmar": calmar,
            "CVaR 95": cvar95
        }

def evaluate(args):
    evaluator = Evaluator(args.model, args.test_data)
    
    # 1. Run Agent
    print("Running Agent...")
    agent_pv, agent_pos = evaluator.run_agent()
    agent_metrics = evaluator.compute_metrics(agent_pv)
    
    # 2. Run B&H
    print("Running Buy & Hold...")
    bh_pv = evaluator.run_benchmark_bh()
    bh_metrics = evaluator.compute_metrics(bh_pv)
    
    # 3. Run Vol-Matched
    print("Running Vol-Matched Benchmark...")
    vol_matched_pv, k_factor = evaluator.run_benchmark_vol_matched(agent_metrics['Ann Vol'])
    vm_metrics = evaluator.compute_metrics(vol_matched_pv)
    
    print("\n--- RESULTS ---")
    results = pd.DataFrame([agent_metrics, bh_metrics, vm_metrics], 
                           index=["Agent", "Buy & Hold", f"Vol-Matched (k={k_factor:.2f})"])
    print(results.T)
    
    # Plotting
    plt.figure(figsize=(12, 8))
    
    # subplot 1: Equity
    plt.subplot(2, 1, 1)
    plt.plot(agent_pv, label="Agent")
    plt.plot(bh_pv, label="Buy & Hold", linestyle="--", alpha=0.5)
    plt.plot(vol_matched_pv, label=f"Vol-Match (k={k_factor:.2f})", linestyle="-.")
    plt.title("Equity Curves (Out-of-Sample)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # subplot 2: Exposure
    plt.subplot(2, 1, 2)
    plt.plot(agent_pos, label="Agent Exposure", color='orange')
    plt.axhline(0, color='black', linewidth=1)
    plt.axhline(1, color='grey', linestyle='--')
    plt.title("Agent Exposure over Time")
    plt.ylabel("Exposure (Position * Price / PV)")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join("plots", "performance_summary.png")
    os.makedirs("plots", exist_ok=True)
    plt.savefig(plot_path)
    print(f"\nPlot saved to {plot_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--test_data", type=str, required=True) # test.csv
    args = parser.parse_args()
    
    evaluate(args)
