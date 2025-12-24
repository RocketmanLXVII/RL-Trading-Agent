import os
import yaml

class Config:
    """
    Production Configuration Loader.
    """
    _config = None
    
    @classmethod
    def load(cls):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(base_dir, 'config', 'production.yaml')
        
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Production configuration not found at: {config_path}")
            
        with open(config_path, 'r') as f:
            cls._config = yaml.safe_load(f)
            
    @classmethod
    def get(cls, section, key, default=None):
        if cls._config is None: cls.load()
        return cls._config.get(section, {}).get(key, default)

    # --- Path Helpers ---
    @classmethod
    def DATA_DIR(cls): return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    @classmethod
    def MODELS_DIR(cls): return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    @classmethod
    def LOGS_DIR(cls): return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")

    # --- Policy ---
    @classmethod
    def MODEL_PATH(cls): 
        model_rel = cls.get('policy', 'model_path')
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base_dir, model_rel)

    # --- Execution ---
    @classmethod
    def TRADE_THRESHOLD(cls): return cls.get('execution', 'trade_threshold', 0.000)
    @classmethod
    def SIGNAL_THRESHOLD(cls): return cls.get('execution', 'signal_threshold', 0.000)
    @classmethod
    def TRANSACTION_COST_BPS(cls): return cls.get('execution', 'transaction_cost_bps', 0.001)
    @classmethod
    def INITIAL_CAPITAL(cls): return cls.get('execution', 'initial_capital', 100000.0)

    # --- Risk ---
    @classmethod
    def MAX_DRAWDOWN_LIMIT(cls): return cls.get('risk', 'max_drawdown_limit', 0.10)
    @classmethod
    def TARGET_VOLATILITY(cls): return cls.get('risk', 'target_volatility', 0.15)
    @classmethod
    def RISK_FREE_RATE(cls): return cls.get('risk', 'risk_free_rate', 0.04)
    @classmethod
    def LAMBDA_VOL(cls): return cls.get('risk', 'lambda_vol', 2.0)
    @classmethod
    def LAMBDA_DRAWDRAWN(cls): return cls.get('risk', 'lambda_drawdown', 10.0)

    # --- Data ---
    @classmethod
    def TRAIN_START(cls): return cls.get('data', 'train_start', '2010-01-01')
    @classmethod
    def TRAIN_END(cls): return cls.get('data', 'train_end', '2018-12-31')
    @classmethod
    def TEST_START(cls): return cls.get('data', 'test_start', '2019-01-01')
    @classmethod
    def TEST_END(cls): return cls.get('data', 'test_end', '2023-12-31')
    @classmethod
    def FEATURES(cls): return cls.get('data', 'features', [])
