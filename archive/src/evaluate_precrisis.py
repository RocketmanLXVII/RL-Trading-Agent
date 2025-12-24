import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.trading_env import TradingEnv
from src.risk_shield import RiskShieldEnv
from src.config import Config
from src.diagnostics import DriftMonitor
from stable_baselines3 import PPO

def run_stress_test(run_name, data_path, model_path, train_ref_path, capital_scale=1.0):
    print(f"\n=== Running {run_name} (Scale: {capital_scale}x) ===")
    
    # 1. Load Data
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    train_ref = pd.read_csv(train_ref_path, index_col=0, parse_dates=True)
    
    # 2. Setup Diagnostics
    monitor = DriftMonitor()
    monitor.fit(train_ref)
    
    # 3. Setup Env
    # Note: We need to inject capital scaling. 
    # The 'ExecutionTradingEnv' logic in TradingEnv uses 'strategic_target' from the model.
    # If we want to scale capital, we can wrap the model or modifying the action before env.step.
    # Approach: Manual Loop
    
    env = TradingEnv(df)
    # Risk Shield
    env = RiskShieldEnv(env, max_drawdown_limit=0.10)
    
    model = PPO.load(model_path)
    
    obs, _ = env.reset()
    done = False
    
    history = []
    drift_halts = 0
    
    while not done:
        # A. Drift Check
        current_idx = env.env.current_step 
        if current_idx < len(df):
            row = df.iloc[current_idx]
            drift = monitor.check_drift(row)
            safety_mult = monitor.get_safety_multiplier(drift)
            if safety_mult == 0.0:
                drift_halts += 1
        else:
            safety_mult = 1.0
            
        # B. Model
        action, _ = model.predict(obs, deterministic=True)
        
        # C. Capital Scaling (and Drift Logic)
        # Apply Safety First
        if safety_mult == 0.0:
            final_action = [0.0]
        else:
            # Apply Scaling
            raw_action = action[0] * capital_scale
            # Start logic clip
            final_action = [np.clip(raw_action, -1.0, 1.0)]
            
        # D. Step
        obs, reward, terminated, truncated, info = env.step(final_action)
        
        # E. Log
        real_env = env.env
        history.append({
            'date': df.index[real_env.current_step-1] if real_env.current_step <= len(df) else None,
            'portfolio_value': real_env.portfolio_value,
            'position': real_env.position,
            'cash': real_env.cash,
            'exposure': (real_env.position * df.iloc[real_env.current_step-1]['Close']) / real_env.portfolio_value if real_env.portfolio_value > 0 else 0,
            'regime': df.iloc[real_env.current_step-1]['regime'] if 'regime' in df.columns else -1,
            'drift_halt': 1 if safety_mult == 0.0 else 0,
            'max_sigma': drift['max_sigma'] if current_idx < len(df) else 0
        })
        
        done = terminated or truncated

    # Analysis
    hist_df = pd.DataFrame(history).set_index('date')
    
    # Metrics
    final_val = hist_df['portfolio_value'].iloc[-1]
    total_ret = final_val / Config.INITIAL_CAPITAL - 1
    ann_ret = (1 + total_ret)**(252/len(hist_df)) - 1
    
    # Drawdown
    dd = (hist_df['portfolio_value'] / hist_df['portfolio_value'].cummax()) - 1
    max_dd = dd.min()
    
    # Exposure Stats
    avg_exp = hist_df['exposure'].abs().mean()
    exp_vol = hist_df['exposure'].std()
    
    # Turnover
    pos_val = hist_df['position'] * df.loc[hist_df.index]['Close'] # Approx
    turnover_daily = pos_val.diff().abs().sum() / len(hist_df) / Config.INITIAL_CAPITAL
    
    print(f"Results for {run_name}:")
    print(f"  Ann Return: {ann_ret*100:.2f}%")
    print(f"  Max Drawdown: {max_dd*100:.2f}%")
    print(f"  Avg Exposure: {avg_exp*100:.1f}%")
    print(f"  Exposure Vol: {exp_vol:.2f}")
    print(f"  Daily Turnover: {turnover_daily*100:.2f}%")
    print(f"  Drift Halts: {drift_halts} days ({drift_halts/len(hist_df)*100:.1f}%)")
    print(f"  Max Drift Sigma: {hist_df['max_sigma'].max():.2f}")
    
    return {
        'name': run_name,
        'ann_ret': ann_ret,
        'max_dd': max_dd,
        'turnover': turnover_daily,
        'avg_exp': avg_exp,
        'drift_halts': drift_halts
    }

def main():
    print("--- Pre-Crisis Stress Test (2005-2007) ---")
    
    data_path = "data/precrisis.csv"
    train_ref = "data/train.csv"
    model_path = "models/best_risk_aware_agent.zip"
    
    # Phase 1: Base (1.0x)
    res_base = run_stress_test("Base Case (1.0x)", data_path, model_path, train_ref, 1.0)
    
    # Phase 4: Scaled (1.5x)
    res_scaled = run_stress_test("Scaled Case (1.5x)", data_path, model_path, train_ref, 1.5)
    
    print("\n--- FINAL VERDICT ---")
    if res_scaled['max_dd'] > -0.10:
        print("PASS: System survives Pre-Crisis regime even at 1.5x leverage.")
    else:
        print("MILD FAIL: System exceeds drawdown limit at 1.5x leverage.")
        
    if res_base['drift_halts'] > len(pd.read_csv(data_path)) * 0.1:
         print("WARNING: System halted >10% of time acting as Drift monitor.")

if __name__ == "__main__":
    main()
