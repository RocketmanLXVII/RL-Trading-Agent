# config.py

class Config:
    # --- General ---
    PROJECT_NAME = "RiskAwareRLTrading"
    RANDOM_SEED = 42
    
    # --- Data ---
    TICKER = "SPY"  # Starting with S&P 500 ETF
    START_DATE = "2010-01-01"
    END_DATE = "2023-12-31"
    INTERVAL = "1d"
    
    # --- Trading Environment ---
    INITIAL_CAPITAL = 100_000.0
    TRANSACTION_COST_BPS = 10.0  # 10 basis points (0.10%)
    
    # --- Risk Constraints ---
    MAX_DRAWDOWN_LIMIT = 0.10  # 10% (Tightened for Alpha Recovery)
    TARGET_VOLATILITY = 0.15   # 15% annualized
    RISK_FREE_RATE = 0.04      # 4% annualized


    # --- Data Processing ---
    TRAIN_SPLIT = 0.6
    VAL_SPLIT = 0.2
    TEST_SPLIT = 0.2
    
    # --- Walk-Forward Training ---
    # We will simulate an expanding window.
    # Initial Train: 2010-2015 (approx 6 years ~ 1500 days)
    # Test Step: 1 year (252 days)
    WF_INITIAL_TRAIN_SIZE = 1500
    WF_TEST_SIZE = 252
    WF_TIMESTEPS_PER_STEP = 50_000 # Shortened for demo, usually much higher
    
    # Feature Engineering
    RSI_WINDOW = 14
    MACD_FAST = 12
    MACD_SLOW = 26
    MACD_SIGNAL = 9
    VOLATILITY_WINDOW = 20
    
    # --- Market Regime (HMM) ---
    HMM_N_COMPONENTS = 3  # Bull, Bear, Sideways
    HMM_COVARIANCE_TYPE = "full"
    HMM_N_ITER = 100
    HMM_SEED = 42

    # --- Reward Hyperparameters (Preliminary) ---
    LAMBDA_VOL = 0.5
    LAMBDA_DRAWDRAWN = 1.0

    # --- PPO Hyperparameters ---
    LEARNING_RATE = 3e-4
    GAMMA = 0.99
    GAE_LAMBDA = 0.95
    CLIP_RANGE = 0.2
    ENTROPY_COEF = 0.01

    # --- Paths ---
    DATA_DIR = "data"
    MODELS_DIR = "models"
    LOGS_DIR = "logs"
