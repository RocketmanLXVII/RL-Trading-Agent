import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from config import Config
from src.risk_engine import RiskEngine

class TradingEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self, df, feature_cols=None):
        super(TradingEnv, self).__init__()
        
        # Data
        self.df = df.reset_index(drop=True)
        self.n_steps = len(self.df)
        self.feature_cols = feature_cols if feature_cols else [c for c in df.columns if c not in ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
        
        print(f"TradingEnv initialized with {self.n_steps} steps.")
        print(f"Features ({len(self.feature_cols)}): {self.feature_cols}")
        
        # Action Space: Target Portfolio Weight [-1, 1]
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        
        # Observation Space: Market Features + Account State
        # Account State: [Portfolio Return, Current Position, Drawdown, Time Progress]
        self.account_dim = 4
        self.obs_shape = (len(self.feature_cols) + self.account_dim,)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=self.obs_shape, dtype=np.float32)
        
        # Initial State
        self.initial_capital = Config.INITIAL_CAPITAL
        self.tc_bps = Config.TRANSACTION_COST_BPS / 10000.0 # Convert bps to decimal
        
        self.current_step = 0
        self.cash = self.initial_capital
        self.position = 0.0 # shares
        self.portfolio_value = self.initial_capital
        self.peak_portfolio_value = self.initial_capital
        self.current_drawdown = 0.0
        self.prev_drawdown = 0.0 # NEW
        self.max_drawdown = 0.0
        
        # Risk Engine
        self.risk_engine = RiskEngine()
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.cash = self.initial_capital
        self.position = 0.0
        self.portfolio_value = self.initial_capital
        self.peak_portfolio_value = self.initial_capital
        self.current_drawdown = 0.0
        self.prev_drawdown = 0.0 # NEW
        self.max_drawdown = 0.0
        self.prev_action = 0.0 # NEW: For Stability Penalty
        self.risk_engine.reset()
        
        observation = self._get_observation()
        info = self._get_info()
        return observation, info

    def step(self, action):
        target_weight = np.clip(action[0], -1, 1)
        
        # --- CASH INTEREST ACCRUAL (NEW) ---
        # Accrue interest on idle cash BEFORE executing trades for the day?
        # Or after? Usually overnight. Let's do it on the 'cash' balance held from previous step.
        daily_rfr = Config.RISK_FREE_RATE / 252.0
        interest = self.cash * daily_rfr
        self.cash += interest
        # Note: This increases total_value automatically in the next few lines.
        
        # 1. Current Price
        current_price = self.df.loc[self.current_step, 'Close']
        
        # 2. Rebalance
        # Value = Cash + Position * Price
        # We assume instantaneous execution at 'Close' (approx)
        total_value = self.cash + self.position * current_price
        target_value = total_value * target_weight
        target_shares = target_value / current_price
        
        delta_shares = target_shares - self.position
        trade_cost = np.abs(delta_shares * current_price) * self.tc_bps
        
        # Update Position and Cash
        self.cash -= (delta_shares * current_price + trade_cost)
        self.position = target_shares
        
        # 3. Step Forward
        self.current_step += 1
        terminated = self.current_step >= self.n_steps - 1
        truncated = False
        
        # 4. Calculate Reward & Next State
        reward = 0.0
        if not terminated:
            next_price = self.df.loc[self.current_step, 'Close']
            new_total_value = self.cash + self.position * next_price
            
            # Returns
            step_return = (new_total_value - total_value) / total_value if total_value > 0 else 0
            
            # Drawdown Update
            if new_total_value > self.peak_portfolio_value:
                self.peak_portfolio_value = new_total_value
            
            self.current_drawdown = (self.peak_portfolio_value - new_total_value) / self.peak_portfolio_value
            self.max_drawdown = max(self.max_drawdown, self.current_drawdown)
            
            # Update internal PV
            self.portfolio_value = new_total_value
            
            # Risk Engine Update
            self.risk_engine.update(step_return)
            
        else:
            # Last step
            pass

        # === REWARD SCALING (NEW) ===
        # Previous logic: reward = step_return - penalty_vol - penalty_dd
        # Issues: vol penalty too large, dd penalty sticky.
        
        if not terminated:
             # --- EXECUTION LAYER (Phase 2 Fix) ---
             # 1. Get Regime
             # We assume 'regime' is in the dataframe. If not, default to 'Choppy' behavior (0.1)
             try:
                 regime = int(self.df.loc[self.current_step, 'regime'])
             except KeyError:
                 regime = 2 # Default to Volatile/Choppy if missing
             
             # 2. Determine Alpha (Aggression)
             # Map: 0=Bull, 1=Bear, 2=Volatile (Based on HMM means usually)
             # Let's verify mapping? HMM means in step 803: 
             # Regime 0: Mean ~0.02, Low Vol (~0.25 cov) -> BULL
             # Regime 1: Mean ~0.01, Med Vol (~0.68 cov) -> CHOPPY?
             # Regime 2: Mean -0.04, High Vol (~2.55 cov) -> BEAR/CRASH
             
             # Design Specs:
             # Bull (0): Entry 0.5, Exit 0.2
             # Bear (2): Entry 0.05, Exit 1.0 (Panic)
             # Choppy (1): Entry 0.1, Exit 0.1
             
             # Determine if Buy or Sell based on CHANGE in target vs current
             # Strategic Target is action[0]
             # Current Position is self.position (shares). Need Weight?
             # Approximate current weight:
             current_weight = (self.position * current_price) / total_value if total_value > 0 else 0
             
             strategic_target = target_weight # The unfiltered policy output
             
             is_buying = strategic_target > current_weight
             
             if regime == 0: # Bull
                 alpha = 0.50 if is_buying else 0.20
             elif regime == 2: # Bear (High Vol)
                 alpha = 0.05 if is_buying else 1.00
             else: # Choppy (1)
                 alpha = 0.10
             
             # 3. Apply Inertia (EMA Smoothing)
             # w_execution = alpha * w_strategic + (1 - alpha) * w_current
             execution_target = alpha * strategic_target + (1 - alpha) * current_weight
             
             # 4. Override for standard step logic
             target_weight = execution_target
             
             # --- REWARD ALIGNMENT (Phase 3 Fix) ---
             # Calculate Risk Metrics (Downside Vol) on REALIZED returns (post-smoothing)
             downside_vol = self.risk_engine.calculate_downside_volatility()
             
             daily_downside_proxy = downside_vol / np.sqrt(252.0)
             daily_target_downside = (Config.TARGET_VOLATILITY / 2.0) / np.sqrt(252.0)
             excess_downside = max(0, daily_downside_proxy - daily_target_downside)
             penalty_vol = Config.LAMBDA_VOL * excess_downside
             
             delta_dd = max(0, self.current_drawdown - self.prev_drawdown)
             penalty_dd = Config.LAMBDA_DRAWDRAWN * delta_dd
             
             # 5. Stability Penalty
             # Penalize change in STRATEGIC target (action), not execution
             # R_stab = -0.05 * |action_t - action_{t-1}|
             prev_action = getattr(self, 'prev_action', 0.0)
             delta_action = abs(strategic_target - prev_action)
             penalty_stability = 0.05 * delta_action
             
             reward = step_return - penalty_vol - penalty_dd - penalty_stability
             
             self.last_reward_components = {
                "return": step_return,
                "interest": interest if 'interest' in locals() else 0.0,
                "vol_penalty": penalty_vol, 
                "dd_penalty": penalty_dd,
                "stab_penalty": penalty_stability,
                "exposure": abs(self.position * current_price / total_value) if total_value > 0 else 0,
                "regime": regime,
                "alpha": alpha
             }
             
             # Update prev state
             self.prev_drawdown = self.current_drawdown
             self.prev_action = strategic_target
             
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info

    def _get_observation(self):
        # Market Features
        # Ensure we don't go out of bounds if terminated
        idx = min(self.current_step, self.n_steps - 1)
        market_obs = self.df.loc[idx, self.feature_cols].values.astype(np.float32)
        
        # Account Features
        ret_feature = (self.portfolio_value - self.initial_capital) / self.initial_capital
        time_feature = self.current_step / self.n_steps
        
        account_obs = np.array([
            ret_feature,
            self.position, # Just raw shares? Maybe leverage? Let's use current weight approx
            self.current_drawdown,
            time_feature
        ], dtype=np.float32)
        
        return np.concatenate((market_obs, account_obs))

    def _get_info(self):
        return {
            "portfolio_value": self.portfolio_value,
            "drawdown": self.current_drawdown,
            "max_drawdown": self.max_drawdown,
            "volatility": self.risk_engine.calculate_volatility(),
            "cvar": self.risk_engine.calculate_cvar(),
            "step": self.current_step,
            "reward_components": getattr(self, "last_reward_components", {})
        }
