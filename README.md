# Risk-Aware RL Trading Agent

A robust, production-grade Reinforcement Learning (RL) trading system designed to monetize predictive signals without violating strict risk constraints. The agent uses **Proximal Policy Optimization (PPO)** augmented with a novel **Execution Logic Layer** (Inertia + Regime Filtering) and a **Risk Shield** (10% Max Drawdown enforcement).

## 🏆 Key Results (Validation 2018-2023)

| Configuration | Sharpe Ratio | Max Drawdown | Verdict |
| :--- | :--- | :--- | :--- |
| Baseline (Raw) | -0.12 | -12.5% | Failed |
| **Baseline + Execution Layer** | **0.34** | **-8.45%** | **SUCCESS (Deployed)** |
| PPO Execution V1 (Retrained) | -1.01 | -14.9% | Failed (Over-exploration) |

**Conclusion:** The optimal system is the pre-trained `best_risk_aware_agent` wrapped in the `ExecutionTradingEnv`. This combination filters market noise while capturing trend signals.

## 🏗 System Architecture

### 1. The Core Agent (PPO)
*   **Algorithm:** PPO (Stable Baselines 3).
*   **Policy:** MLP.
*   **State:** 11-dim vector (Log Returns, Volatility, RSI, MACD, Regime).
*   **Action:** Strategic Target Allocation [-1.0, 1.0].

### 2. The Execution Layer (New)
Sits between the agent and the market to prevent "whipsaws."
*   **Inertia:** Applies Exponential Moving Average (EMA) smoothing to target weights.
*   **Regime Awareness:**
    *   **Bull:** Fast Entry / Slow Exit.
    *   **Bear:** Slow Entry / Instant Exit.
    *   **Choppy:** Slow Entry / Slow Exit.
*   **Stability Reward:** Penalizes rapid changes in strategic targets.

### 3. The Risk Shield
*   **Hard Constraint:** Hard-stops trading if Drawdown > 10%.
*   **Soft Constraint:** Adds "Downside Volatility" penalty to the reward function.

## 🚀 Installation

1.  **Clone the repository:**
    ```bash
    git clone <repo_url>
    cd rl-trading-agent
    ```

2.  **Create Virtual Environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## 🛠 Usage

### 1. Data Preparation
Download and process market data (calculates features, HMM regimes, and normalizes):
```bash
python src/data_processor.py
python src/regime_detector.py
```

### 2. Validation / Backtest (The Winner)
Run the "Golden Configuration" (Baseline + Execution Layer) on out-of-sample data:
```bash
python src/validate_benchmark.py \
  --model models/best_risk_aware_agent.zip \
  --risk_shield on \
  --start 2018-01-01 \
  --end 2023-12-31
```

### 3. Training (Optional)
To retrain the agent from scratch (Warning: difficult to converge):
```bash
python src/train_agent.py \
  --agent_name ppo_custom_v1 \
  --timesteps 3000000 \
  --risk_shield on
```

## 📂 Project Structure

*   `src/trading_env.py`: Gym environment with Execution Layer & Reward logic.
*   `src/risk_engine.py`: Volatility and CVaR calculations.
*   `src/risk_shield.py`: Safety wrapper for drawdown enforcement.
*   `src/data_processor.py`: Feature engineering pipeline.
*   `models/`: Saved PPO checkpoints.
*   `logs/`: Tensorboard logs.

## 📜 License
MIT License.
