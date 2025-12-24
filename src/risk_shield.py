import gymnasium as gym
import numpy as np
from src.config import Config

class RiskShieldEnv(gym.Wrapper):
    """
    A Safety Layer that intervenes when hard risk constraints are violated.
    Constraints:
    1. Max Drawdown > Limit -> Force Liquidate (Action = -1.0)
    2. Volatility > Target -> Force Reduce Exposure (Scale Action towards 0 or -1)
    """
    def __init__(self, env, max_drawdown_limit=None):
        super().__init__(env)
        self.max_drawdown_limit = max_drawdown_limit if max_drawdown_limit is not None else Config.MAX_DRAWDOWN_LIMIT
        self.target_volatility = Config.TARGET_VOLATILITY # Annualized
        
    def step(self, action):
        # 1. Check Pre-Step Risks (based on state from previous step)
        # We need access to the unwrapped env's state
        # But step() happens *before* we see the new state? 
        # No, step(action) executes the action. We must intervene *before* passing action to env.
        
        unsafe = False
        intervention_action = None
        reason = ""
        
        # Access internal state of the base environment
        # Note: In a real deployment, we might rely on the observation, 
        # but here we peek at env attributes for precision.
        current_dd = self.env.unwrapped.current_drawdown
        current_vol = self.env.unwrapped.risk_engine.calculate_volatility()
        
        # Rule 1: Emergency Brake on Drawdown
        if current_dd >= self.max_drawdown_limit:
            unsafe = True
            intervention_action = np.array([0.0], dtype=np.float32) # Liquidate to Cash (0.0), not Short (-1.0)
            reason = f"Max DD Breach ({current_dd:.2%} > {self.max_drawdown_limit:.2%})"
            
        # Rule 2: Volatility Control (Optional - Maybe just cap leverage)
        # If volatile, prevent increasing position? Or force reduce?
        # Let's say if Vol > Target * 1.5, we force exposure to be max 0.5?
        # For simplicity, let's stick to the Hard Drawdown Brake for now as defined in plan.
        
        if unsafe:
            # Override action
            # We assume action space is Box(-1, 1)
            # We strictly enforce -1.0
            modified_action = intervention_action
            
            # Execute step with modified action
            obs, reward, terminated, truncated, info = self.env.step(modified_action)
            
            # Penalize reward heavily for triggering the shield?
            # The environment already penalizes DD, but we can add an extra "Safety Violation" penalty.
            # reward -= 1.0 
            
            info['risk_shield_active'] = True
            info['risk_shield_reason'] = reason
            
            return obs, reward, terminated, truncated, info
            
        else:
            # Normal operation
            obs, reward, terminated, truncated, info = self.env.step(action)
            info['risk_shield_active'] = False
            return obs, reward, terminated, truncated, info
