import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from src.trading_env import TradingEnv
from src.config import Config
import os

class RobustnessValidator:
    def __init__(self, model_path, data_components):
        """
        model_path: Path to frozen model
        data_components: List of CSV paths [train, val, test]
        """
        print("Loading and merging data...")
        dfs = []
        for p in data_components:
            df = pd.read_csv(p, index_col=0, parse_dates=True)
            dfs.append(df)
        
        self.full_df = pd.concat(dfs).sort_index()
        # Remove duplicates if any overlap
        self.full_df = self.full_df[~self.full_df.index.duplicated(keep='first')]
        
        print(f"Full Dataset Range: {self.full_df.index.min()} to {self.full_df.index.max()}")
        print(f"Total rows: {len(self.full_df)}")
        
        self.model = PPO.load(model_path)
        
        # Pre-calculate Full Equity Curve once to avoid re-running env 50 times
        # We can then slice the equity curve.
        # EXCEPT for state-dependent things (like prev_drawdown) if we restart env.
        # But 'Backtest' usually means running through the history.
        # IF we want to test "Rolling Window Performance", we can just run ONCE 
        # and then slice the result PV.
        
        print("Running full history simulation...")
        self.full_pv, self.full_exposure, self.full_regimes = self._run_simulation(self.full_df)
        aligned_index = self.full_df.index[1:] if len(self.full_pv) == len(self.full_df) - 1 else self.full_df.index[-len(self.full_pv):]
        
        self.full_pv = pd.Series(self.full_pv, index=aligned_index)
        self.full_exposure = pd.Series(self.full_exposure, index=aligned_index)
        self.full_regimes = pd.Series(self.full_regimes, index=aligned_index)
        
    def _run_simulation(self, df):
        env = TradingEnv(df)
        obs, _ = env.reset()
        pv = []
        exposure = []
        regimes = []
        
        terminated = False
        truncated = False
        
        # PV logs at end of step. Initial capital not in log unless we prepend.
        # TradingEnv logs portfolio_value in info.
        
        # We need to prepend initial capital to match index length or handle offsets.
        # Let's collect step-wise.
        
        curr_pv = Config.INITIAL_CAPITAL
        
        while not terminated and not truncated:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            curr_pv = info['portfolio_value']
            pv.append(curr_pv)
            
            # Exposure
            price = df.iloc[env.current_step-1]['Close'] # step is already incremented
            exp = (env.position * price) / curr_pv
            exposure.append(exp)
            
            # Regime
            regimes.append(df.iloc[env.current_step-1]['regime'])
            
        return pv, exposure, regimes

    def compute_metrics(self, pv_series):
        if len(pv_series) < 10:
            return {}
            
        ret_series = pv_series.pct_change().dropna()
        
        total_ret = (pv_series.iloc[-1] - pv_series.iloc[0]) / pv_series.iloc[0]
        
        # Annualized
        days = (pv_series.index[-1] - pv_series.index[0]).days
        years = days / 365.25
        if years == 0: years = 0.001
        
        ann_ret = (1 + total_ret)**(1/years) - 1
        ann_vol = ret_series.std() * np.sqrt(252)
        
        sharpe = (ann_ret - Config.RISK_FREE_RATE) / ann_vol if ann_vol > 0 else 0
        
        # DD
        dd = (pv_series / pv_series.cummax()) - 1
        max_dd = dd.min()
        
        calmar = ann_ret / abs(max_dd) if max_dd != 0 else 0
        
        return {
            "Ann Ret": ann_ret,
            "Ann Vol": ann_vol,
            "Sharpe": sharpe,
            "Max DD": max_dd,
            "Calmar": calmar
        }

    def run_expanding_window(self):
        print("\n--- Expanding Window Analysis ---")
        start_year = self.full_df.index.year[0]
        end_year = self.full_df.index.year[-1]
        
        results = []
        
        for y in range(start_year + 1, end_year + 1):
            # Window 0: Start to Year y
            cutoff = f"{y}-12-31"
            window_pv = self.full_pv.loc[:cutoff]
            
            metrics = self.compute_metrics(window_pv)
            metrics['Window End'] = y
            results.append(metrics)
            
        results_df = pd.DataFrame(results).set_index("Window End")
        print(results_df)
        return results_df

    def run_rolling_window(self, window_years=3, step_years=1):
        print(f"\n--- Rolling Window Analysis ({window_years}y, step {step_years}y) ---")
        start_year = self.full_df.index.year[0]
        end_year = self.full_df.index.year[-1]
        
        results = []
        
        for y_start in range(start_year, end_year - window_years + 2, step_years):
            y_end = y_start + window_years - 1
            
            start_date = f"{y_start}-01-01"
            end_date = f"{y_end}-12-31"
            
            window_pv = self.full_pv.loc[start_date:end_date]
            
            if len(window_pv) < 200:
                continue
                
            metrics = self.compute_metrics(window_pv)
            metrics['Window'] = f"{y_start}-{y_end}"
            results.append(metrics)
            
        results_df = pd.DataFrame(results).set_index("Window")
        print(results_df)
        return results_df

    def run_sub_period_eval(self):
        print("\n--- Sub-Period (Regime) Analysis ---")
        # Align regimes with dates
        regime_series = self.full_regimes
        
        # We need returns per regime to calc stats per regime
        # Equity curve slicing per regime is tricky because disjoint time segments.
        # Instead, calculate Returns, filter by regime, then aggregat metrics.
        
        rets = self.full_pv.pct_change().dropna()
        # Re-align regimes to rets (missing first day)
        regimes_aligned = regime_series.reindex(rets.index)
        
        stats = []
        regime_map = {0: "Bull", 1: "Bear", 2: "Volatile"} # Assuming mapping from regime_detector
        
        for r_code in sorted(regimes_aligned.unique()):
            r_rets = rets[regimes_aligned == r_code]
            
            # Count days
            n_days = len(r_rets)
            if n_days < 10: continue
            
            # Ann Ret: mean * 252 (simple approximation since non-contiguous)
            ann_ret = r_rets.mean() * 252
            ann_vol = r_rets.std() * np.sqrt(252)
            sharpe = (ann_ret - Config.RISK_FREE_RATE) / ann_vol if ann_vol > 0 else 0
            
            # Max DD is theoretically meaningless on disjoint series, but we can compute average drawdown depth?
            # Or just omit.
            # Let's skip Calmar/MDD for disjoint regimes.
            
            stats.append({
                "Regime": regime_map.get(int(r_code), str(int(r_code))),
                "Days": n_days,
                "Ann Ret": ann_ret,
                "Ann Vol": ann_vol,
                "Sharpe": sharpe
            })
            
        stats_df = pd.DataFrame(stats).set_index("Regime")
        print(stats_df)
        return stats_df

    def plot_results(self, exp_df, roll_df):
        os.makedirs("plots/validation", exist_ok=True)
        
        # 1. Expanding Metrics
        exp_df[['Sharpe', 'Calmar']].plot(kind='bar', figsize=(10, 5))
        plt.title("Metrics over Expanding Time Windows (Cumulative)")
        plt.grid(axis='y')
        plt.tight_layout()
        plt.savefig("plots/validation/phase1_expanding_metrics.png")
        
        # 2. Rolling Metrics
        roll_df[['Ann Ret', 'Max DD']].plot(marker='o', figsize=(10, 5))
        plt.title("Rolling 3-Year Performance")
        plt.grid()
        plt.tight_layout()
        plt.savefig("plots/validation/phase1_rolling_metrics.png")
        
        # 3. Full Equity with Regime overlay
        plt.figure(figsize=(12, 6))
        plt.plot(self.full_pv, label="Equity", color='black', linewidth=1)
        
        # Color background by regime
        # This is expensive to plot bar by bar, so we use span
        # Simple approach: scatter points?
        # Better: fill_between
        
        # Map regimes to Y range
        ymin, ymax = self.full_pv.min(), self.full_pv.max()
        
        regime_series = self.full_regimes
        
        # Create masks
        bull = regime_series == 0
        bear = regime_series == 1
        vol = regime_series == 2
        
        plt.fill_between(self.full_pv.index, ymin, ymax, where=bull, color='green', alpha=0.1, label='Bull')
        plt.fill_between(self.full_pv.index, ymin, ymax, where=bear, color='red', alpha=0.1, label='Bear')
        plt.fill_between(self.full_pv.index, ymin, ymax, where=vol, color='orange', alpha=0.1, label='Volatile')
        
        plt.title("Full History Equity Curve (2010-2023) by Regime")
        plt.legend()
        plt.yscale('log')
        plt.grid(True, which='both', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig("plots/validation/phase1_equity_regimes.png")

import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/best_risk_aware_agent", help="Path to model")
    args = parser.parse_args()

    val = RobustnessValidator(
        model_path=args.model,
        data_components=[
            "data/train.csv",
            "data/validation.csv",
            "data/test.csv"
        ]
    )
    
    exp = val.run_expanding_window()
    roll = val.run_rolling_window()
    reg = val.run_sub_period_eval()
    
    val.plot_results(exp, roll)
    
    # Save CSVs
    exp.to_csv("plots/validation/metrics_expanding.csv")
    roll.to_csv("plots/validation/metrics_rolling.csv")
    reg.to_csv("plots/validation/metrics_regime.csv")

if __name__ == "__main__":
    main()
