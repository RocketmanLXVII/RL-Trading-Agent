import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.trading_env import TradingEnv
from src.config import Config
from stable_baselines3 import PPO

def calculate_metrics(returns):
    ann_ret = returns.mean() * 252
    ann_vol = returns.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    
    cum_ret = (1 + returns).cumprod()
    roll_max = cum_ret.cummax()
    dd = (cum_ret - roll_max) / roll_max
    max_dd = dd.min()
    
    return {
        'AnnRet': ann_ret,
        'AnnVol': ann_vol,
        'Sharpe': sharpe,
        'MaxDD': max_dd
    }

def run_agent_curve(df):
    model = PPO.load("models/best_risk_aware_agent.zip")
    env = TradingEnv(df)
    env.tc_bps = 0.001 # 10bps
    
    obs, _ = env.reset()
    done = False
    vals = []
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        vals.append(env.portfolio_value)
        done = terminated or truncated
        
    return pd.Series(vals, index=df.index[:len(vals)]).pct_change().dropna()

def main():
    print("--- Phase 2: Factor Comparison ---")
    data_path = "data/test.csv"
    df = pd.read_csv(data_path, index_col=0, parse_dates=True).loc["2018-01-01":"2023-12-31"]
    
    # 1. Agent Returns
    agent_ret = run_agent_curve(df)
    
    # 2. SPY Returns
    spy_ret = df['Close'].pct_change().dropna()
    spy_ret = spy_ret.loc[agent_ret.index]
    
    # 3. Vol-Targeted SPY (Match Agent Vol)
    agent_vol = agent_ret.std() * np.sqrt(252)
    spy_vol_hist = spy_ret.rolling(20).std() * np.sqrt(252)
    vt_weights = (agent_vol / spy_vol_hist).shift(1).clip(0, 2.0)
    vt_ret = (spy_ret * vt_weights).dropna()
    
    # 4. Trend Following (200d MA)
    ma200 = df['Close'].rolling(200).mean()
    trend_signal = (df['Close'] > ma200).astype(int).shift(1)
    trend_ret = (spy_ret * trend_signal).dropna().loc[agent_ret.index]
    
    # 5. 60/40 Proxy (60% SPY, 40% Cash/Zero)
    balanced_ret = spy_ret * 0.60
    
    factors = {
        'Agent': agent_ret,
        'Buy&Hold': spy_ret,
        'VolTarget': vt_ret,
        'TrendFollow': trend_ret,
        '60/40': balanced_ret
    }
    
    print(f"{'Strategy':<15} {'AnnRet%':<10} {'AnnVol%':<10} {'Sharpe':<10} {'MaxDD%':<10}")
    for name, rets in factors.items():
        m = calculate_metrics(rets)
        print(f"{name:<15} {m['AnnRet']*100:<10.2f} {m['AnnVol']*100:<10.2f} {m['Sharpe']:<10.2f} {m['MaxDD']*100:<10.2f}")

if __name__ == "__main__":
    main()
