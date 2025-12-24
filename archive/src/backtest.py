import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from stable_baselines3 import PPO
from src.trading_env import TradingEnv
from src.config import Config

class Backtester:
    def __init__(self, model_path, test_data_path):
        self.model_path = model_path
        self.data_path = test_data_path
        self.df = pd.read_csv(self.data_path, index_col=0, parse_dates=True)
        # Handle HMM legacy if needed (model expects it)
        # If the model expects 'regime' col and it's in csv, we are good.
        
    def compute_metrics(self, portfolio_values):
        """Computes financial metrics from a series of portfolio values."""
        # Convert to Series
        pv = pd.Series(portfolio_values)
        returns = pv.pct_change().dropna()
        
        # 1. Total Return
        total_return = (pv.iloc[-1] - pv.iloc[0]) / pv.iloc[0]
        
        # 2. Annualized Stats
        # Assuming Daily
        mean_ret = returns.mean() * 252
        volatility = returns.std() * np.sqrt(252)
        
        # 3. Sharpe
        sharpe = (mean_ret / volatility) if volatility > 0 else 0
        
        # 4. Sortino
        neg_ret = returns[returns < 0]
        downside_std = neg_ret.std() * np.sqrt(252)
        sortino = (mean_ret / downside_std) if downside_std > 0 else 0
        
        # 5. Max Drawdown
        cum_max = pv.cummax()
        drawdown = (pv - cum_max) / cum_max
        max_dd = drawdown.min()
        
        # 6. Calmar
        calmar = (mean_ret / abs(max_dd)) if max_dd != 0 else 0
        
        # 7. Win Rate
        win_rate = len(returns[returns > 0]) / len(returns)
        
        return {
            "Total Return": total_return,
            "Ann. Return": mean_ret,
            "Ann. Volatility": volatility,
            "Sharpe Ratio": sharpe,
            "Sortino Ratio": sortino,
            "Max Drawdown": max_dd,
            "Calmar Ratio": calmar,
            "Win Rate": win_rate
        }

    def run_strategy(self):
        print(f"Loading model from {self.model_path}...")
        model = PPO.load(self.model_path)
        
        env = TradingEnv(self.df)
        obs, info = env.reset()
        
        portfolio_values = [Config.INITIAL_CAPITAL]
        
        terminated = False
        truncated = False
        
        while not terminated and not truncated:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            portfolio_values.append(info['portfolio_value'])
            
        return portfolio_values

    def run_benchmark(self):
        """Buy and Hold Strategy."""
        # Start with Initial Capital. Calculate shares we can buy at Open of day 0 (or Close).
        # TradingEnv simulates execution at Close.
        # Let's approximate: Buy at Close of step 0 (effectively day 0).
        # Easier: Normalized performance of the underlying asset scaled to Intial Capital.
        
        initial_price = self.df.iloc[0]['Close']
        shares = Config.INITIAL_CAPITAL / initial_price
        
        # Value = shares * Price
        # This ignores transaction costs for the one-time buy, which is standard for benchmarks.
        benchmark_values = self.df['Close'] * shares
        return benchmark_values.tolist()

    def plot_results(self, strategy_pv, benchmark_pv, title="Backtest Results"):
        plt.figure(figsize=(12, 6))
        
        dates = self.df.index
        # Validate lengths
        # Strategy PV might have N+1 points (Init + N steps)
        # Benchmark PV has N points (from DataFrame).
        # Env steps: N.
        # strategy_pv includes t=0 (init).
        # We should align them.
        
        # Strategy PV len = N+1 (0..N)
        # Dates len = N.
        # Let's assume strategy_pv[1:] aligns with dates.
        
        # Strategy PV might have N+1 (init) or N depending on implementation.
        # Benchmark PV has N.
        # Dates has N.
        
        y_strat = strategy_pv
        if len(y_strat) > len(dates):
            y_strat = strategy_pv[1:] # Drop initial if it exceeds
            
        # Ensure lengths match exactly
        min_len = min(len(dates), len(y_strat), len(benchmark_pv))
        
        plt.plot(dates[:min_len], y_strat[:min_len], label="RL Agent", linewidth=2)
        plt.plot(dates[:min_len], benchmark_pv[:min_len], label="Buy & Hold (SPY)", linestyle="--", alpha=0.7)
        
        plt.title(title)
        plt.ylabel("Portfolio Value ($)")
        plt.xlabel("Date")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        os.makedirs("plots", exist_ok=True)
        save_path = os.path.join("plots", "backtest_equity_curve.png")
        plt.savefig(save_path)
        print(f"Equity curve saved to {save_path}")
        plt.close()

def main():
    # Use the model trained in Step 7
    model_path = os.path.join(Config.MODELS_DIR, "ppo_trading_final")
    test_data = os.path.join(Config.DATA_DIR, "test.csv")
    
    backtester = Backtester(model_path, test_data)
    
    print("Running RL Strategy...")
    strat_pv = backtester.run_strategy()
    
    print("Running Benchmark...")
    bench_pv = backtester.run_benchmark()
    
    print("\n--- Performance metrics (Test Set) ---")
    strat_metrics = backtester.compute_metrics(strat_pv)
    bench_metrics = backtester.compute_metrics(bench_pv)
    
    results = pd.DataFrame([strat_metrics, bench_metrics], index=["RL Agent", "Buy & Hold"])
    print(results.T)
    
    backtester.plot_results(strat_pv, bench_pv)

if __name__ == "__main__":
    main()
