import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from src.config import Config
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
        self.account_dim = 4
        self.obs_shape = (len(self.feature_cols) + self.account_dim,)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=self.obs_shape, dtype=np.float32)
        
        # Initial State
        self.initial_capital = Config.INITIAL_CAPITAL()
        self.tc_bps = Config.TRANSACTION_COST_BPS() / 10000.0 # Convert bps to decimal
        
        self.current_step = 0
        self.cash = self.initial_capital
        self.position = 0.0 # shares
        self.portfolio_value = self.initial_capital
        self.peak_portfolio_value = self.initial_capital
        self.current_drawdown = 0.0
        self.prev_drawdown = 0.0 
        self.max_drawdown = 0.0
        self.prev_action = 0.0
        self.history = []
        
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
        self.prev_drawdown = 0.0
        self.max_drawdown = 0.0
        self.prev_action = 0.0
        self.history = []
        self.risk_engine.reset()
        
        observation = self._get_observation()
        info = self._get_info()
        return observation, info

    def step(self, action):
        target_weight = np.clip(action[0], -1, 1)
        
        # --- CASH INTEREST ACCRUAL ---
        daily_rfr = Config.RISK_FREE_RATE() / 252.0
        interest = self.cash * daily_rfr
        self.cash += interest
        
        # 1. Current Price
        current_price = self.df.loc[self.current_step, 'Close']
        regime = self.df.loc[self.current_step, 'regime'] if 'regime' in self.df.columns else 0.0
        
        # Calculate Returns (for Risk Engine)
        if self.current_step > 0:
            prev_price = self.df.loc[self.current_step - 1, 'Close']
            log_ret = np.log(current_price / prev_price) if prev_price > 0 else 0.0
            self.risk_engine.update(log_ret)
            
        # 2. Execution Logic (Inertia + Gating)
        
        # Correctly calc current weight using fresh price
        fresh_total_value = self.cash + self.position * current_price
        current_weight = (self.position * current_price) / fresh_total_value if fresh_total_value > 0 else 0
        
        # A. Signal Discipline
        raw_signal = target_weight 
        
        if abs(raw_signal) < Config.SIGNAL_THRESHOLD():
            strategic_target = current_weight # HOLD if signal weak
        else:
            strategic_target = raw_signal
            
        is_buying = strategic_target > current_weight
        
        # B. Alpha (Inertia)
        if regime == 0: # Bull
            alpha_base = 0.10 # Stability
        elif regime == 2: # Bear
            alpha_base = 0.10 # Damped Panic
        else: # Choppy
            alpha_base = 0.05
            
        # C. Vol Scaling
        current_annual_vol = self.risk_engine.calculate_volatility()
        target_vol = Config.TARGET_VOLATILITY()
        if current_annual_vol < 0.01: current_annual_vol = 0.01
        
        vol_scalar = np.clip(target_vol / current_annual_vol, 0.0, 1.0)
        alpha = alpha_base * vol_scalar
        
        if regime == 2 and not is_buying:
            alpha = 0.10 # Damped Panic
        else:
            alpha = np.clip(alpha, 0.0, 1.0)
            
        execution_target = alpha * strategic_target + (1 - alpha) * current_weight
        
        # D. Turnover Gating
        threshold = Config.TRADE_THRESHOLD()
        diff = abs(execution_target - current_weight)
        
        target_shares = None
        
        if diff < threshold:
            target_weight = current_weight
            target_shares = self.position # EXPLICIT HOLD
        else:
            target_weight = execution_target
            
        # E. Rebalance
        if target_shares is None:
            total_value = self.cash + self.position * current_price
            target_value = total_value * target_weight
            target_shares = target_value / current_price
            
        delta_shares = target_shares - self.position
        trade_cost = np.abs(delta_shares * current_price) * self.tc_bps
        
        self.cash -= (delta_shares * current_price + trade_cost)
        self.position = target_shares
        
        # Update Portfolio Value
        self.portfolio_value = self.cash + self.position * current_price
        
        # Track Drawdown
        if self.portfolio_value > self.peak_portfolio_value:
            self.peak_portfolio_value = self.portfolio_value
        self.current_drawdown = (self.portfolio_value - self.peak_portfolio_value) / self.peak_portfolio_value
        self.max_drawdown = min(self.max_drawdown, self.current_drawdown)
        
        # Step Forward
        self.current_step += 1
        terminated = self.current_step >= self.n_steps - 1
        truncated = False
        
        # Calculate Reward
        step_return = (self.portfolio_value - fresh_total_value) / fresh_total_value if fresh_total_value > 0 else 0
        
        # Risk Penalties
        downside_vol = self.risk_engine.calculate_downside_volatility()
        daily_downside_proxy = downside_vol / np.sqrt(252.0)
        daily_target_downside = (Config.TARGET_VOLATILITY() / 2.0) / np.sqrt(252.0)
        excess_downside = max(0, daily_downside_proxy - daily_target_downside)
        penalty_vol = Config.LAMBDA_VOL() * excess_downside
        
        delta_dd = max(0, self.current_drawdown - self.prev_drawdown)
        penalty_dd = Config.LAMBDA_DRAWDRAWN() * delta_dd
        
        # Stability Penalty
        prev_action = getattr(self, 'prev_action', 0.0)
        delta_action = abs(strategic_target - prev_action)
        penalty_stability = 0.05 * delta_action
        
        reward = step_return - penalty_vol - penalty_dd - penalty_stability
        
        # Info
        self.last_reward_components = {
            "return": step_return,
            "regime": regime,
            "alpha": alpha,
            "exposure": abs(current_weight)
        }
        
        self.prev_drawdown = self.current_drawdown
        self.prev_action = strategic_target
        
        # Track History
        self.history.append({
            'step': self.current_step,
            'portfolio_value': self.portfolio_value,
            'position': self.position,
            'cash': self.cash,
            'Close': current_price,
            'drawdown': self.current_drawdown,
            'regime': regime
        })
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info

    def _get_observation(self):
        idx = min(self.current_step, self.n_steps - 1)
        # Use .values to ignore index alignment
        market_obs = self.df.iloc[idx][self.feature_cols].values.astype(np.float32)
        
        ret_feature = (self.portfolio_value - self.initial_capital) / self.initial_capital
        time_feature = self.current_step / self.n_steps
        
        account_obs = np.array([
            ret_feature,
            self.position,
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
            "step": self.current_step,
            "reward_components": getattr(self, "last_reward_components", {})
        }
