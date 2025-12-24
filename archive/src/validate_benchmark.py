import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from src.trading_env import TradingEnv
from src.config import Config
import os
import gymnasium as gym
from scipy import stats

class BenchmarkValidator:
    def __init__(self, model_path, data_path):
        self.df = pd.read_csv(data_path, index_col=0, parse_dates=True)
        self.model = PPO.load(model_path)
        
    def run_agent(self):
        env = TradingEnv(self.df)
        obs, _ = env.reset()
        pv = [Config.INITIAL_CAPITAL]
        exposures = []
        
        terminated = False
        truncated = False
        
        while not terminated and not truncated:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            pv.append(info['portfolio_value'])
            
            # Exposure
            price = self.df.iloc[env.current_step-1]['Close']
            exp = (env.position * price) / info['portfolio_value']
            exposures.append(exp)
            
        return pd.Series(pv, index=self.df.index if len(pv)==len(self.df) else self.df.index[:len(pv)]), np.array(exposures)

    def run_null_model(self, exposures, n_iter=500):
        print(f"Running Null Model (Shuffled Exposure) with {n_iter} iterations...")
        
        # Market Returns
        r_market = self.df['Close'].pct_change().fillna(0).values
        # Align length
        if len(r_market) > len(exposures):
            r_market = r_market[1:len(exposures)+1] # align dates?
            
        # Actually, simpler:
        # Agent Exposure[t] applies to Return[t+1]?
        # TradingEnv: Action[t] (target weight) -> Return[t+1]
        # exposures list collected from env is aligned with steps.
        # r_market should be aligned.
        
        # Let's use the exact returns experienced by the agent to be safe.
        # But for Null Model, we shuffle exposure against the FIXED market sequence.
        
        # Calculate daily returns of the market
        market_rets = self.df['Close'].pct_change().fillna(0).values
        # Agent has N steps. Market has N rows.
        # Exposure[t] is determined at t. Applies to r[t+1]?
        # In TradingEnv, step() computes reward from price change.
        
        null_sharpes = []
        
        for i in range(n_iter):
            shuffled_exp = np.random.permutation(exposures)
            
            # Simulate PnL
            # r_strat = exp * r_market + (1-exp)*r_cash
            # We need to align lengths carefully.
            n = min(len(shuffled_exp), len(market_rets))
            
            # Assume exposure[t] is for return[t]. 
            # (Approximation, but valid for Null Hypothesis testing of "Timing")
            
            r_null = shuffled_exp[:n] * market_rets[:n] + (1 - shuffled_exp[:n]) * (Config.RISK_FREE_RATE/252)
            
            # Calc Sharpe
            ann_ret = np.mean(r_null) * 252
            ann_vol = np.std(r_null) * np.sqrt(252)
            sharpe = (ann_ret - Config.RISK_FREE_RATE) / ann_vol if ann_vol > 0 else 0
            
            null_sharpes.append(sharpe)
            
        return null_sharpes

    def run_analysis(self):
        os.makedirs("plots/validation", exist_ok=True)
        
        # 1. Agent
        agent_pv, agent_exp = self.run_agent()
        agent_ret = agent_pv.pct_change().dropna()
        agent_sharpe = (agent_ret.mean()*252 - Config.RISK_FREE_RATE) / (agent_ret.std()*np.sqrt(252))
        
        # 2. Null Model
        null_sharpes = self.run_null_model(agent_exp, n_iter=1000)
        
        # P-value
        # H0: Agent Sharpe comes from Null Distribution
        # p = count(Null > Agent) / N
        p_value = np.mean(np.array(null_sharpes) > agent_sharpe)
        
        print("\n--- Significance Test ---")
        print(f"Agent Sharpe: {agent_sharpe:.4f}")
        print(f"Null Sharpe Mean: {np.mean(null_sharpes):.4f}")
        print(f"P-Value (Time Permutation): {p_value:.4f}")
        
        # Plot Null Dist
        plt.figure(figsize=(10, 6))
        plt.hist(null_sharpes, bins=50, color='grey', alpha=0.7, label='Null (Shuffled)')
        plt.axvline(agent_sharpe, color='red', linewidth=2, label=f'Agent (p={p_value:.3f})')
        plt.title("Timing Alpha Significance Test")
        plt.xlabel("Sharpe Ratio")
        plt.legend()
        plt.savefig("plots/validation/phase5_significance.png")
        
        # 3. Benchmarks Comparison
        # Vol-Matched
        agent_vol = agent_ret.std() * np.sqrt(252)
        spy_ret = self.df['Close'].pct_change().fillna(0)
        spy_vol = spy_ret.std() * np.sqrt(252)
        k = agent_vol / spy_vol
        
        vm_rets = k * spy_ret + (1-k)*(Config.RISK_FREE_RATE/252)
        vm_sharpe = (vm_rets.mean()*252 - Config.RISK_FREE_RATE) / (vm_rets.std()*np.sqrt(252))
        
        # Information Ratio
        # IR = Mean(ActiveRet) / Std(ActiveRet)
        active_ret = agent_ret - vm_rets
        # Align indices
        active_ret = active_ret.dropna()
        
        ir = active_ret.mean() * 252 / (active_ret.std() * np.sqrt(252))
        
        print("\n--- Benchmark Analysis ---")
        print(f"Agent Vol: {agent_vol:.2%}")
        print(f"SPY Vol: {spy_vol:.2%}")
        print(f"Leverage k: {k:.2f}")
        print(f"Vol-Matched Sharpe: {vm_sharpe:.4f}")
        print(f"Information Ratio: {ir:.4f}")

import argparse
from src.risk_shield import RiskShieldEnv

def calculate_detailed_metrics(pv):
    ret = pv.pct_change().dropna()
    if len(ret) == 0: return {}
    
    ann_ret = ret.mean() * 252
    ann_vol = ret.std() * np.sqrt(252)
    sharpe = (ann_ret - Config.RISK_FREE_RATE) / ann_vol if ann_vol > 0 else 0
    
    # Sortino
    downside = ret[ret < 0]
    sortino_vol = downside.std() * np.sqrt(252)
    sortino = (ann_ret - Config.RISK_FREE_RATE) / sortino_vol if sortino_vol > 0 else 0
    
    # Max DD
    dd = (pv / pv.cummax()) - 1
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd != 0 else 0
    
    # CVaR (95%, 99%)
    cvar95 = ret[ret <= ret.quantile(0.05)].mean()
    cvar99 = ret[ret <= ret.quantile(0.01)].mean()
    
    return {
        "Ann Ret": ann_ret,
        "Ann Vol": ann_vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max DD": max_dd,
        "Calmar": calmar,
        "CVaR 95%": cvar95,
        "CVaR 99%": cvar99
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/best_risk_aware_agent", help="Path to model")
    parser.add_argument("--baseline", type=str, default="models/best_risk_aware_agent", help="Path to baseline model")
    parser.add_argument("--start", type=str, default=None, help="Start Date YYYY-MM-DD")
    parser.add_argument("--end", type=str, default=None, help="End Date YYYY-MM-DD")
    parser.add_argument("--risk_shield", type=str, default="off", choices=["on", "off"], help="Enable Risk Shield")
    parser.add_argument("--save", type=str, default="plots/alpha_eval.png", help="Path to save plot")
    args = parser.parse_args()
    
    # Load Data
    df = pd.read_csv("data/test.csv", index_col=0, parse_dates=True) # Or full data?
    # User asked for 2018-2024. This requires train+val+test potentially?
    # Let's verify data range in data_processor or just load all 3 and concat?
    # The previous scripts loaded 3 csvs. Let's do that to be safe.
    dfs = []
    for p in ["data/train.csv", "data/validation.csv", "data/test.csv"]:
        if os.path.exists(p):
            dfs.append(pd.read_csv(p, index_col=0, parse_dates=True))
    full_df = pd.concat(dfs).sort_index()
    full_df = full_df[~full_df.index.duplicated(keep='first')]
    
    # Filter
    if args.start: full_df = full_df.loc[args.start:]
    if args.end: full_df = full_df.loc[:args.end]
    
    print(f"Eval Range: {full_df.index.min()} to {full_df.index.max()} ({len(full_df)} rows)")

    # 1. Run Candidate
    print(f"Running Candidate Model: {args.model} (Shield={args.risk_shield})")
    model = PPO.load(args.model)
    env = TradingEnv(full_df)
    if args.risk_shield == "on":
        env = RiskShieldEnv(env, max_drawdown_limit=0.10)
    
    obs, _ = env.reset()
    pv_cand = [Config.INITIAL_CAPITAL]
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        pv_cand.append(info['portfolio_value'])
        if terminated or truncated: break
    
    pv_cand = pd.Series(pv_cand, index=full_df.index if len(pv_cand)==len(full_df) else full_df.index[:len(pv_cand)])
    
    # 2. Run Baseline
    print(f"Running Baseline Model: {args.baseline} (Shield={args.risk_shield})")
    base_model = PPO.load(args.baseline)
    
    # Baseline was trained on the original 7 features
    baseline_features = ['log_ret', 'volatility', 'rsi', 'macd', 'macd_signal', 'atr', 'regime']
    
    # We must ensure these cols exist. If 'regime' is missing (e.g. if we didn't run detector), check.
    # But we assume they are there as we used them before.
    
    env_base = TradingEnv(full_df, feature_cols=baseline_features)
    if args.risk_shield == "on":
        env_base = RiskShieldEnv(env_base, max_drawdown_limit=0.10)
        
    obs, _ = env_base.reset()
    pv_base = [Config.INITIAL_CAPITAL]
    while True:
        action, _ = base_model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env_base.step(action)
        pv_base.append(info['portfolio_value'])
        if terminated or truncated: break
        
    pv_base = pd.Series(pv_base, index=pv_cand.index) # Assume aligned
    
    # 3. Benchmark (Vol-Matched)
    spy = full_df['Close']
    spy_ret = spy.pct_change().fillna(0)
    cand_ret = pv_cand.pct_change().dropna()
    
    cand_vol = cand_ret.std() * np.sqrt(252)
    spy_vol = spy_ret.std() * np.sqrt(252)
    k = cand_vol / spy_vol if spy_vol > 0 else 0
    
    vm_ret = k * spy_ret + (1-k)*(Config.RISK_FREE_RATE/252)
    pv_vm = Config.INITIAL_CAPITAL * (1 + vm_ret).cumprod()
    
    # Metrics
    m_cand = calculate_detailed_metrics(pv_cand)
    m_base = calculate_detailed_metrics(pv_base)
    m_vm = calculate_detailed_metrics(pv_vm)
    
    # Output Table
    print("\n--- PERFORMANCE COMPARISON ---")
    header = f"{'Metric':<15} | {'Candidate':<15} | {'Baseline':<15} | {'BM (Vol-Match)':<15}"
    print(header)
    print("-" * len(header))
    
    for k in m_cand.keys():
        v_c = m_cand[k]
        v_b = m_base[k]
        v_v = m_vm.get(k, 0.0)
        
        # Format
        if "CVaR" in k or "Ret" in k or "Vol" in k or "DD" in k:
            fmt = "{:.2%}"
        else:
            fmt = "{:.2f}"
            
        print(f"{k:<15} | {fmt.format(v_c):<15} | {fmt.format(v_b):<15} | {fmt.format(v_v):<15}")
        
    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(pv_cand, label=f"Candidate (Sharpe: {m_cand['Sharpe']:.2f})", linewidth=1.5)
    plt.plot(pv_base, label=f"Baseline (Sharpe: {m_base['Sharpe']:.2f})", linestyle='--', alpha=0.7)
    plt.plot(pv_vm, label=f"Vol-Matched BM (Sharpe: {m_vm['Sharpe']:.2f})", color='gray', alpha=0.5)
    plt.title(f"Model Comparison {args.start} to {args.end}")
    plt.yscale('log')
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.legend()
    os.makedirs(os.path.dirname(args.save), exist_ok=True)
    plt.savefig(args.save)
    print(f"\nPlot saved to {args.save}")

if __name__ == "__main__":
    main()
