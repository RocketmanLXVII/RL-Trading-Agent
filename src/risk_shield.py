import gymnasium as gym
import numpy as np
from src.config import Config

class RiskShieldEnv(gym.Wrapper):
    """
    A Safety Layer that intervenes when hard risk constraints are violated.
    Constraints:
    1. Max Drawdown > Limit -> Force Liquidate (Action = 0.0)
    """
    def __init__(self, env, max_drawdown_limit=None):
        super().__init__(env)
        self.max_drawdown_limit = max_drawdown_limit if max_drawdown_limit is not None else Config.MAX_DRAWDOWN_LIMIT()
        self.target_volatility = Config.TARGET_VOLATILITY() # Annualized
        
    def step(self, action):
        # 1. Check Pre-Step Risks
        unsafe = False
        intervention_action = None
        reason = ""
        
        # Access internal state of the base environment
        current_dd = self.env.unwrapped.current_drawdown
        
        # Rule 1: Emergency Brake on Drawdown
        if current_dd >= self.max_drawdown_limit:
            unsafe = True
            intervention_action = np.array([0.0], dtype=np.float32) # Liquidate to Cash
            reason = f"Max DD Breach ({current_dd:.2%} > {self.max_drawdown_limit:.2%})"
            
        if unsafe:
            # Override action
            modified_action = intervention_action
            
            # Execute step with modified action
            obs, reward, terminated, truncated, info = self.env.step(modified_action)
            
            info['risk_shield_active'] = True
            info['risk_shield_reason'] = reason
            
            return obs, reward, terminated, truncated, info
            
        else:
            # Normal operation
            obs, reward, terminated, truncated, info = self.env.step(action)
            if info is None: info = {}
            info['risk_shield_active'] = False
            return obs, reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)
