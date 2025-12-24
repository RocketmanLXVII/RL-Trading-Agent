import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.trading_env import TradingEnv
from src.risk_shield import RiskShieldEnv
from src.config import Config
from stable_baselines3 import PPO

def run_backtest(model_path, data_path, start_date, end_date, cost_bps, rf_rate=0.0):
    # Load Data
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    df = df.loc[start_date:end_date]
    
    # Setup Env with custom cost
    # Patch Global Config for this run
    original_rfr = Config.RISK_FREE_RATE
    Config.RISK_FREE_RATE = rf_rate
    
    # Setup Env with custom cost
    env = TradingEnv(df)
    env.tc_bps = cost_bps / 10000.0
    print(f"DEBUG: Set env.tc_bps to {env.tc_bps} (Scenario: {cost_bps} bps)")
    
    # Wrap in Risk Shield
    env = RiskShieldEnv(env, max_drawdown_limit=0.10)
    
    # Load Model
    model = PPO.load(model_path)
    
    obs, _ = env.reset()
    done = False
    
    portfolio_values = []
    positions = []
    cash_balances = []
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        # info dict might vary, let's trust the env object which is right here
        # RiskShield wraps TradingEnv. 
        real_env = env.env 
        
        portfolio_values.append(real_env.portfolio_value)
        cash_balances.append(real_env.cash)
        positions.append(real_env.position * df.iloc[real_env.current_step-1]['Close']) 
        
        done = terminated or truncated
        
    # Restore Config
    Config.RISK_FREE_RATE = original_rfr
    
    # Calculate Metrics
    portfolio = pd.Series(portfolio_values, index=df.index[:len(portfolio_values)])
    returns = portfolio.pct_change().dropna()
    
    # Net Annualized Return (from Env final value)
    # Env already included interest (if any)
    final_val = portfolio.iloc[-1]
    total_ret = final_val / Config.INITIAL_CAPITAL - 1
    ann_ret = (1 + total_ret)**(252/len(portfolio)) - 1
    
    # Stub variables for printer compatibility
    interest_income = 0.0 # already in final_val
        
    pos_series = pd.Series(positions)
    turnover_dollars = pos_series.diff().abs().sum()
    avg_turnover = turnover_dollars / len(portfolio) / Config.INITIAL_CAPITAL # Daily turnover %
    
    # Compute Max Drawdown manually
    roll_max = portfolio.cummax()
    drawdown = (portfolio - roll_max) / roll_max
    max_dd_val = drawdown.min()
    
    return {
        'cost_bps': cost_bps,
        'rf_rate': rf_rate,
        'ann_ret': ann_ret,
        'sharpe': returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0,
        'max_dd': max_dd_val,
        'turnover_daily': avg_turnover,
        'final_value': final_val,
        'interest_earned': 0.0
    }

def main():
    print("--- Phase 1: Absolute Profitability Check ---")
    model_path = "models/best_risk_aware_agent.zip"
    data_path = "data/test.csv" # 2018-2023 (Test Set)
    
    # Scenarios
    scenarios = [
        {'cost': 10, 'rf': 0.0},
        {'cost': 10, 'rf': 0.04}, # Base + Yield
        {'cost': 20, 'rf': 0.04}, # 2x Cost
        {'cost': 50, 'rf': 0.04}  # 5x Cost
    ]
    
    results = []
    for s in scenarios:
        res = run_backtest(model_path, data_path, "2018-01-01", "2023-12-31", s['cost'], s['rf'])
        results.append(res)
        
    # Validation Table
    print(f"{'Cost(bps)':<10} {'RF(%)':<8} {'AnnRet%':<10} {'Sharpe':<8} {'MaxDD%':<8} {'Turnover%':<10} {'Interest$':<10}")
    for r in results:
        print(f"{r['cost_bps']:<10} {r['rf_rate']*100:<8.1f} {r['ann_ret']*100:<10.2f} {r['sharpe']:<8.2f} {r['max_dd']*100:<8.2f} {r['turnover_daily']*100:<10.2f} {r['interest_earned']:.0f}")

if __name__ == "__main__":
    main()
