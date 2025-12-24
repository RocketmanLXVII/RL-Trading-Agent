import numpy as np

class SignalAdapter:
    """
    Axis 3: Signal Interface (Future-Proofing)
    Decouples the Execution Engine from the Alpha Source.
    Any model (RL, ML, Heuristic) must implement or be wrapped by this interface.
    """
    
    def __init__(self, model_type="ppo", model_artifact=None):
        self.model_type = model_type
        self.model = model_artifact
        
    def get_signal(self, observation, info=None):
        """
        Returns the Strategic Target Allocation [-1.0, 1.0].
        """
        signal = 0.0
        
        if self.model_type == "ppo" and self.model is not None:
            # PPO predict returns (action, _state)
            action, _ = self.model.predict(observation, deterministic=True)
            signal = action[0]
            
        elif self.model_type == "heuristic":
            # Example: Simple Moving Average Cross
            # Access logic here if observation allows, or pass external Data
            # For now returns placeholder
            signal = 0.0
            
        elif self.model_type == "external_alpha":
            # Hook for Phase 13 features
            signal = 0.0 # TODO: Hook up
            
        # SANITIZATION
        # 1. Handle NaNs
        if np.isnan(signal):
            signal = 0.0
            
        # 2. Hard Clip (Safety)
        signal = np.clip(signal, -1.0, 1.0)
        
        return signal

    def load_ppo(self, path):
        from stable_baselines3 import PPO
        self.model = PPO.load(path)
        self.model_type = "ppo"
        print(f"SignalAdapter loaded PPO model from {path}")
