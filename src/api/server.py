import os
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from contextlib import asynccontextmanager
from stable_baselines3 import PPO
import datetime

from src.config import Config
from src.trading_env import TradingEnv
from src.risk_shield import RiskShieldEnv
from src.diagnostics import DriftMonitor

# --- Pydantic Models ---

class RunRequest(BaseModel):
    mode: str
    date_start: Optional[str] = None
    date_end: Optional[str] = None

class RollingRequest(BaseModel):
    mode: str
    window_days: int = 756
    step_days: int = 30

class ScenarioRequest(BaseModel):
    scenario: str # flash_crash, vol_shock, slow_grind, bull_trend

class SimulationMeta(BaseModel):
    mode: str
    model_version: str
    policy_status: str

class SimulationMetrics(BaseModel):
    annual_return: float
    sharpe: float
    max_drawdown: float
    turnover: float
    drift_green: float
    drift_yellow: float
    drift_red: float

class SimulationTimeseries(BaseModel):
    dates: list[str]
    equity: list[float]
    drawdown: list[float]
    exposure: list[float]
    drift_cap: list[float]
    drift_sigma: list[float]

class RunResponse(BaseModel):
    meta: SimulationMeta
    metrics: SimulationMetrics
    timeseries: SimulationTimeseries

class RollingWindowResult(BaseModel):
    window_start: str
    window_end: str
    annual_return: float
    sharpe: float
    max_drawdown: float

class RollingResponse(BaseModel):
    meta: SimulationMeta
    series: List[RollingWindowResult]

# --- Global State & Lifespan ---

class GlobalState:
    model = None
    ref_data = None

ml_systems = GlobalState()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load Model & Data
    print("--- SYSTEM STARTUP ---")
    
    # 1. Load Config
    try:
        Config.load()
        print("Configuration loaded.")
    except Exception as e:
        print(f"CRITICAL: Failed to load config: {e}")
        raise e

    # 2. Load Reference Data
    ref_path = os.path.join(Config.DATA_DIR(), "processed_data.csv")
    if os.path.exists(ref_path):
        ml_systems.ref_data = pd.read_csv(ref_path, index_col=0, parse_dates=True)
        print(f"Reference data loaded: {ml_systems.ref_data.shape}")
    else:
        print(f"CRITICAL: Reference data missing at {ref_path}")
    
    # 3. Load Model
    model_path = Config.MODEL_PATH()
    # Handle implicit .zip
    full_model_path = model_path if model_path.endswith('.zip') else model_path + ".zip"
    
    if os.path.exists(full_model_path):
        ml_systems.model = PPO.load(model_path)
        print(f"Frozen Policy loaded from {model_path}")
    else:
        print(f"CRITICAL: Model missing at {model_path}")

    yield
    
    # Shutdown
    print("--- SYSTEM SHUTDOWN ---")
    ml_systems.model = None
    ml_systems.ref_data = None

app = FastAPI(title="Smart Defensive Equity Overlay API", version="1.0-final", lifespan=lifespan)

# --- CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Helper Functions ---

def run_simulation_on_data(df_run: pd.DataFrame, mode: str) -> RunResponse:
    # Initialize Drift Monitor (using global ref data for fitting)
    monitor = DriftMonitor()
    drift_features = ['log_ret', 'volatility', 'rsi']
    df_train = ml_systems.ref_data.loc[Config.TRAIN_START():Config.TRAIN_END()]
    if not df_train.empty:
        monitor.fit(df_train[drift_features])
    
    # Init Envs
    env = TradingEnv(df_run, feature_cols=Config.FEATURES())
    env = RiskShieldEnv(env, max_drawdown_limit=Config.MAX_DRAWDOWN_LIMIT())
    
    # Execution Loop
    obs, info = env.reset()
    done = False
    
    # Collections
    ts_dates = []
    ts_equity = []
    ts_drawdown = []
    ts_exposure = []
    ts_drift_cap = []
    ts_drift_sigma = []
    
    safety_mult_log = []

    while not done:
        # A. Drift Check
        current_idx = env.unwrapped.current_step
        if current_idx < len(env.unwrapped.df):
            full_row = env.unwrapped.df.iloc[current_idx]
            row = full_row[drift_features]
            drift_result = monitor.check_drift(row)
            safety_mult = monitor.get_safety_multiplier(drift_result)
            max_sigma = drift_result.get('max_sigma', 0.0)
        else:
            safety_mult = 1.0
            max_sigma = 0.0
            
        # B. Model Prediction
        # Force deterministic for consistent simulation
        action, _ = ml_systems.model.predict(obs, deterministic=True)
        
        # C. Safety Clipping
        raw_action = action[0]
        clipped_action = np.clip(raw_action, -safety_mult, safety_mult)
        action[0] = clipped_action
        
        # D. Step
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # E. Record Step Data
        latest_hist = env.unwrapped.history[-1]
        
        current_date_idx = latest_hist['step']
        if current_date_idx < len(df_run):
            date_str = str(df_run.index[current_date_idx].date())
        else:
            date_str = "N/A"

        ts_dates.append(date_str)
        ts_equity.append(float(latest_hist['portfolio_value']))
        ts_drawdown.append(float(latest_hist['drawdown']))
        
        val = latest_hist['portfolio_value']
        if val > 0:
            weight = (latest_hist['position'] * latest_hist['Close']) / val
        else:
            weight = 0.0
        ts_exposure.append(float(weight))

        ts_drift_cap.append(float(safety_mult))
        ts_drift_sigma.append(float(max_sigma))
        safety_mult_log.append(safety_mult)

    # Compute Metrics
    hist_df = pd.DataFrame(env.unwrapped.history)
    hist_df['returns'] = hist_df['portfolio_value'].pct_change().fillna(0)
    
    ann_ret = hist_df['returns'].mean() * 252
    ann_vol = hist_df['returns'].std() * np.sqrt(252)
    sharpe = (ann_ret - Config.RISK_FREE_RATE()) / ann_vol if ann_vol > 0 else 0.0
    max_dd = env.unwrapped.max_drawdown
    
    delta_shares = hist_df['position'].diff().abs().fillna(0)
    turnover_usd = delta_shares * hist_df['Close']
    turnover_pct_series = turnover_usd / hist_df['portfolio_value']
    avg_turnover = turnover_pct_series.mean() * 252

    sm_arr = np.array(safety_mult_log)
    green = np.mean(sm_arr == 1.0)
    yellow = np.mean(sm_arr == 0.5)
    red = np.mean(sm_arr == 0.0)

    return RunResponse(
        meta=SimulationMeta(
            mode=mode,
            model_version="v1.0-final",
            policy_status="frozen"
        ),
        metrics=SimulationMetrics(
            annual_return=float(ann_ret),
            sharpe=float(sharpe),
            max_drawdown=float(max_dd),
            turnover=float(avg_turnover),
            drift_green=float(green),
            drift_yellow=float(yellow),
            drift_red=float(red)
        ),
        timeseries=SimulationTimeseries(
            dates=ts_dates,
            equity=ts_equity,
            drawdown=ts_drawdown,
            exposure=ts_exposure,
            drift_cap=ts_drift_cap,
            drift_sigma=ts_drift_sigma
        )
    )

def get_base_dataframe(mode: str) -> pd.DataFrame:
    if mode == "precrisis":
        data_path = os.path.join(Config.DATA_DIR(), "precrisis.csv")
        if not os.path.exists(data_path):
            raise HTTPException(status_code=404, detail="Precrisis dataset not found")
        df = pd.read_csv(data_path, index_col=0, parse_dates=True)
        # Verify range
        return df.loc["2005-01-01":"2007-12-31"]
    elif mode == "validation":
        # validation uses processed data 2018-2023
        return ml_systems.ref_data.loc["2018-01-01":"2023-12-31"]
    else:
        raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")

def apply_scenario(df: pd.DataFrame, scenario: str) -> pd.DataFrame:
    df_mod = df.copy()
    close = df_mod['Close'].values
    n = len(close)
    
    if scenario == "flash_crash":
        # -20% drop over 5 days in middle
        mid = n // 2
        for i in range(5):
            close[mid+i] *= (1.0 - 0.04) # approx 20% total (compounded)
            
    elif scenario == "slow_grind":
        # -30% over last 100 days
        start_decay = max(0, n - 100)
        decay = np.linspace(1.0, 0.7, n - start_decay)
        close[start_decay:] *= decay
        
    elif scenario == "vol_shock":
        # Triple volatility via noise
        noise = np.random.normal(0, 0.02, n)
        close *= (1 + noise)
        
    elif scenario == "bull_trend":
        # Steady growth +50%
        drift = np.linspace(1.0, 1.5, n)
        close *= drift
    else:
        raise HTTPException(status_code=400, detail=f"Unknown scenario: {scenario}")
        
    df_mod['Close'] = close
    # Recalculate derived features (critical for Env)
    # Recompute log_ret
    df_mod['log_ret'] = np.log(df_mod['Close'] / df_mod['Close'].shift(1)).fillna(0)
    # Recompute volatility
    df_mod['volatility'] = df_mod['log_ret'].rolling(window=21).std().fillna(method='bfill')
    # Recompute RSI
    delta = df_mod['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df_mod['rsi'] = 100 - (100 / (1 + rs)).fillna(50)
    
    return df_mod.dropna()

# --- Routes ---

@app.get("/health")
def health_check():
    if ml_systems.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok"}

@app.get("/modes")
def get_modes():
    return [
        {"id": "validation", "label": "Post-Crisis Validation (2018–2023)"},
        {"id": "precrisis", "label": "Pre-Crisis Stability Test (2005–2007)"}
    ]

@app.post("/run", response_model=RunResponse)
def run_simulation_endpoint(request: RunRequest):
    if ml_systems.model is None: raise HTTPException(status_code=503, detail="System not ready: Model missing")
    if ml_systems.ref_data is None: raise HTTPException(status_code=503, detail="System not ready: Data missing")

    df_run = get_base_dataframe(request.mode)
    
    # Date Filtering
    start = request.date_start or str(df_run.index[0].date())
    end = request.date_end or str(df_run.index[-1].date())
    
    # Slice using string dates
    df_sliced = df_run.loc[start:end]
    if len(df_sliced) < 250:
        raise HTTPException(status_code=400, detail="Time window too short (min 250 bars)")

    return run_simulation_on_data(df_sliced, request.mode)

@app.post("/rolling", response_model=RollingResponse)
def run_rolling_endpoint(request: RollingRequest):
    if ml_systems.model is None: raise HTTPException(status_code=503, detail="Model missing")
    if ml_systems.ref_data is None: raise HTTPException(status_code=503, detail="Data missing")
    
    df_run = get_base_dataframe(request.mode)
    window_results = []
    
    # Rolling Logic
    window_days = request.window_days
    step_days = request.step_days
    
    start_dt = df_run.index[0]
    end_dt = df_run.index[-1]
    
    current_start = start_dt
    
    # Max duration to avoid infinite loops if config weird
    while True:
        current_end = current_start + datetime.timedelta(days=window_days)
        if current_end > end_dt:
            break
            
        # Get slice
        df_slice = df_run.loc[current_start:current_end]
        
        if len(df_slice) > 200: # Sanity check for trading days
            # Run sim
            res = run_simulation_on_data(df_slice, request.mode)
            m = res.metrics
            window_results.append(RollingWindowResult(
                window_start=str(current_start.date()),
                window_end=str(current_end.date()),
                annual_return=m.annual_return,
                sharpe=m.sharpe,
                max_drawdown=m.max_drawdown
            ))
            
        current_start += datetime.timedelta(days=step_days)

    return RollingResponse(
        meta=SimulationMeta(mode=request.mode, model_version="v1.0-final", policy_status="frozen"),
        series=window_results
    )

@app.post("/scenario", response_model=RunResponse)
def run_scenario_endpoint(request: ScenarioRequest):
    if ml_systems.model is None: raise HTTPException(status_code=503, detail="Model missing")
    if ml_systems.ref_data is None: raise HTTPException(status_code=503, detail="Data missing")
    
    # Scenarios always run on validation set base for now
    mode = "validation" 
    df_base = get_base_dataframe(mode)
    
    df_scenario = apply_scenario(df_base, request.scenario)
    
    return run_simulation_on_data(df_scenario, f"scenario_{request.scenario}")

if __name__ == "__main__":
    import uvicorn
    # For local testing
    uvicorn.run(app, host="0.0.0.0", port=8000)
