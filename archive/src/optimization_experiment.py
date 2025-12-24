import pandas as pd
import numpy as np
from src.trading_env import TradingEnv
from src.risk_shield import RiskShieldEnv
import sys
from src.config import Config
from stable_baselines3 import PPO

# --- EXPERIMENT CONFIG ---
print(f"DEBUG: TradingEnv loaded from: {sys.modules['src.trading_env'].__file__}")
DATA_PATH = "data/test.csv" # 2018-2023
MODEL_PATH = "models/best_risk_aware_agent.zip"
COST_BPS = 10.0

from src.diagnostics import DriftMonitor

# ...

def run_experiment(name, env_modifier=None, capital_scale=1.0, conditional_scaling=False):
    print(f"\n--- Running Experiment: {name} ---")
    
    # 1. Load Data
    df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True).loc["2018-01-01":"2023-12-31"]
    
    # Monitor Setup
    if conditional_scaling:
        train_ref = pd.read_csv("data/train.csv", index_col=0, parse_dates=True)
        monitor = DriftMonitor()
        monitor.fit(train_ref)
    
    # 2. Setup Env
    env = TradingEnv(df)
    env.tc_bps = COST_BPS / 10000.0
    
    # Apply Modifier (for Phase 2/3/4)
    if env_modifier:
        env = env_modifier(env)
        
    # Wrap in Risk Shield
    env = RiskShieldEnv(env, max_drawdown_limit=0.10)
    
    model = PPO.load(MODEL_PATH)
    
    obs, _ = env.reset()
    done = False
    
    history = []
    
    while not done:
        # A. Get Action
        action, _ = model.predict(obs, deterministic=True)
        
        # B. Capital Scaling (Phase 3)
        current_scale = capital_scale
        
        if conditional_scaling:
            real_env = env.env
            current_idx = real_env.current_step
            if current_idx < len(df):
                row = df.iloc[current_idx]
                
                # Check Drift
                drift = monitor.check_drift(row)
                safety = monitor.get_safety_multiplier(drift)
                
                if safety == 0.0:
                    current_scale = 0.0
                else:
                    # Check Regime & Vol
                    # Regime: 0=Bull, 1=Bull/Choppy, 2=Bear
                    # We want to scale UP in Regimes 0 and 1.
                    # We scale DOWN (to 1.0 or less) in Regime 2.
                    regime = row['regime'] if 'regime' in row else 2
                    vol = row['volatility'] if 'volatility' in row else 999.0
                    
                    if regime != 2 and vol < Config.TARGET_VOLATILITY:
                        current_scale = 1.5
                    else:
                        current_scale = 1.0 # Or 1.0
            else:
                current_scale = 1.0

        final_action = [np.clip(action[0] * current_scale, -1.0, 1.0)]
        
        # C. Step
        obs, reward, terminated, truncated, info = env.step(final_action)
        
        # D. Log
        real_env = env.env
        history.append({
            'date': df.index[real_env.current_step-1] if real_env.current_step <= len(df) else None,
            'portfolio_value': real_env.portfolio_value,
            'position': real_env.position,
            'exposure': (real_env.position * df.iloc[real_env.current_step-1]['Close']) / real_env.portfolio_value if real_env.portfolio_value > 0 else 0
        })
        
        done = terminated or truncated
        
    # Metrics
    df_hist = pd.DataFrame(history).set_index('date')
    final_val = df_hist['portfolio_value'].iloc[-1]
    
    total_ret = final_val / Config.INITIAL_CAPITAL - 1
    ann_ret = (1 + total_ret)**(252/len(df_hist)) - 1
    
    dd = (df_hist['portfolio_value'] / df_hist['portfolio_value'].cummax()) - 1
    max_dd = dd.min()
    
    # Turnover (Corrected)
    # daily_turnover ($) = |pos_t - pos_{t-1}| * price_t
    # We need price aligned.
    prices = df.loc[df_hist.index]['Close']
    delta_shares = df_hist['position'].diff().abs().fillna(0)
    turnover_daily_dollars = (delta_shares * prices).sum()
    turnover_daily = turnover_daily_dollars / len(df_hist) / Config.INITIAL_CAPITAL
    
    # Sharpe
    rets = df_hist['portfolio_value'].pct_change().dropna()
    sharpe = rets.mean() / rets.std() * np.sqrt(252) if rets.std() > 0 else 0
    
    print(f"Results [{name}]:")
    print(f"  Ann Return: {ann_ret*100:.2f}%")
    print(f"  Sharpe:     {sharpe:.2f}")
    print(f"  Max DD:     {max_dd*100:.2f}%")
    print(f"  Turnover:   {turnover_daily*100:.2f}%")
    
    return {
        'name': name,
        'ann_ret': ann_ret,
        'sharpe': sharpe,
        'max_dd': max_dd,
        'turnover': turnover_daily
    }

def main():
    # Phase 2: Turnover Reduced (Baseline with new Env logic)
    stats_p2 = run_experiment("Phase 2: Turnover Reduced")
    
    # Phase 3: Conditional Scaling (1.5x)
    stats_p3 = run_experiment("Phase 3: Conditional Scaling (1.5x)", conditional_scaling=True)
    
    return stats_p3

if __name__ == "__main__":
    main()
