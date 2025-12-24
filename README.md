# Smart Defensive Equity Overlay (v1.0-final)

**Status:** DEPLOYED / FROZEN  
**Date:** 2025-12-24  
**License:** MIT

> [!NOTE]
> This system is production-ready in its current form. The core policy is frozen. No further optimization is ongoing.

## 1. Overview

The **Smart Defensive Equity Overlay** is a comprehensive trading system designed to monetize predictive signals while enforcing strict capital preservation constraints. It operates effectively in volatile markets by separating signal generation from execution logic and employing rigorous risk governance.

### What It Does
The system manages long/short equity exposure based on a learned policy (PPO), but filters these signals through a multi-stage execution and safety pipeline. It defaults to a cash position when market conditions are uncertain or out-of-distribution (OOD).

### Problem Solved
Standard machine learning trading systems often fail due to:
*   **Overtrading:** Reacting to noise rather than signal.
*   **Regime Blindness:** Trading aggressively during structural breaks.
*   **Lack of Hard Controls:** Relying solely on the model's loss function for risk management.

This system solves these issues by treating the ML model as merely a "suggestion engine," with final authority held by deterministic execution rules and risk shields.

### Differentiation
*   **Architecture:** Explicit separation of Signal (Policy), Execution (Filtering), and Risk (Gating).
*   **Behavior:** Default-to-cash under uncertainty.
*   **Governance:** Hard constraints on drawdown and drift.

> **Statement of Intent:** This is not a pure alpha-generation system. It is a risk-aware execution framework around a learned policy.

## 2. Design Philosophy

The system is built upon four guiding principles:

1.  **Capital Preservation First:** Return maximization is secondary to preventing ruin.
2.  **Risk Overrides Intent:** If the Policy conflicts with the Risk Shield, the Risk Shield always wins.
3.  **Uncertainty Equals Inaction:** When the market enters an unrecognized regime (Drift), exposure is mechanically reduced, not increased.
4.  **Fail Safely:** The system is designed to degrade gracefully into a cash position if constraints are breached.

This philosophy was chosen to ensure robustness in real-world deployment, where non-stationarity and tail events are inevitable.

## 3. System Architecture

The pipeline processes data in three distinct layers:

### Layer 1: Policy (Signal Generation)
*   **Component:** Frozen PPO Agent (`best_risk_aware_agent`).
*   **Input:** Stationary features (Log Returns, Volatility, RSI).
*   **Output:** Strategic Target Allocation $[-1.0, 1.0]$.
*   **Role:** Identifies potential trade opportunities based on learned patterns.

### Layer 2: Execution (Filtering & Smoothing)
*   **Batching:** Trades are executed on a **Weekly** cadence to reduce noise and transaction costs.
*   **Trade Threshold (3%):** Rebalancing only occurs if the target allocation differs from the current position by at least 3%.
*   **Signal Threshold (10%):** The agent must express confidence (signal magnitude) greater than 10% to initiate a trade.
*   **Alpha Clamping ($\alpha = 0.10$):** Position changes are damped to prevent "whipsaw" losses in choppy markets.

### Layer 3: Drift & Risk (Governance)
*   **DriftMonitor:** detect out-of-distribution (OOD) market regimes using Z-scores of stationary features.
    *   **GREEN** ($< 2\sigma$): 100% Exposure Allowed.
    *   **YELLOW** ($2\sigma - 4\sigma$): 50% Exposure Cap.
    *   **RED** ($\ge 4\sigma$): 0% Exposure (Forced Liquidation).
*   **RiskShield:** A hard-stop mechanism that liquidates the portfolio if the Peak-to-Trough Drawdown exceeds **-10%**.

## 4. Data & Features

The system consumes daily OHLCV market data.

### Feature Selection
The model relies exclusively on **stationary** features to ensure generalization across different price levels and eras:
*   `log_ret`: Logarithmic returns (scale-invariant).
*   `volatility`: Rolling standard deviation of returns.
*   `rsi`: Relative Strength Index (momentum).

**Note:** Non-stationary features (e.g., Raw Price, SMA levels) are strictly excluded from the policy input to prevent overfitting to specific historical price regimes.

## 5. Performance & Outputs

Performance is evaluated on fixed, non-overlapping historical windows. These results are reproducible and frozen.

### Metric Snapshot (Post-Crisis 2018-2023)
*   **Annualized Return:** 6.48%
*   **Max Drawdown:** -10.12% (Gap Tolerance Accepted)
*   **Turnover:** 8.40%

### Output Visualizations
*   **Equity Curve:** Shows the cumulative value of the portfolio. Flat regions indicate periods where the system moved to Cash/Safety.
*   **Drawdown:** Visualizes the depth of losses, demonstrating the effectiveness of the -10% hard limit.
*   **Exposure:** Displays the net position $[-1, 1]$ over time, illustrating the effect of weekly batching and drift caps.
*   **Drift Distribution:** A breakdown of time spent in GREEN, YELLOW, and RED regimes.

![Equity Curve](plots/final/equity_curve_validation.png)
![Drawdown](plots/final/drawdown_validation.png)
![Exposure](plots/final/exposure_vs_time_validation.png)

## 6. How to Run

### Setup
1.  Initialize environment:
    ```bash
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```
2.  Set Python path:
    ```bash
    export PYTHONPATH=$PYTHONPATH:.
    ```

### Execution Modes
*   **Production:** Runs the strategy on the full dataset (simulating current day).
    ```bash
    python src/deploy.py --mode production
    ```
*   **Validation:** Reproduces the certified results on the 2018-2023 test set and generates plots.
    ```bash
    python src/deploy.py --mode validation --save-plots
    ```
*   **Pre-Crisis:** Runs a sanity check on the 2005-2007 out-of-sample period.
    ```bash
    python src/deploy.py --mode precrisis --save-plots
    ```

## 7. Repository Structure

*   `config/`: Contains `production.yaml` (**LOCKED**). Defines thresholds and constraints.
*   `models/`: Contains `best_risk_aware_agent.zip` (**FROZEN**). The trained PPO policy.
*   `src/`: Production source code.
    *   `deploy.py`: Main entry point and orchestration.
    *   `trading_env.py`: Execution logic and state management.
    *   `risk_shield.py`: Safety wrapper.
    *   `diagnostics.py`: Drift monitoring logic.
*   `plots/final/`: Certified validation plots.
*   `docs/`: Detailed technical documentation.

## 8. Limitations & Non-Goals

*   **Not HFT:** This system is not designed for high-frequency trading. It operates on a weekly rebalancing cadence.
*   **No Guarantee:** Past performance is not indicative of future results. The system is not guaranteed to outperform the market or generate positive returns.
*   **Cost Sensitivity:** While turnover is low, performance is sensitive to transaction costs > 10bps.
*   **No Leverage:** The system is not designed for leveraged deployment. Max exposure is 1.0.
*   **Static Policy:** The PPO agent does not learn online. It requires periodic retraining (outside the scope of this runtime) to adapt to fundamental market shifts.

## 9. Reproducibility & Governance

*   **Reproducibility:** All results can be deterministic reproduced using the `validation` mode and the locked `production.yaml`.
*   **Governance:** The configuration files are marked as `LOCKED`. Any change to parameters (e.g., lifting the Trade Threshold) constitutes a new version and requires a full validation cycle.
*   **Safety Overrides:** In a live setting, the Risk Shield operates autonomously. If the -10% drawdown limit is breached, the system is designed to halt trading until manual intervention.

## 10. License & Disclaimer

**License:** MIT

**Disclaimer:** This software is for educational and research purposes only. It does not constitute investment advice. The authors and contributors are not responsible for any financial losses incurred through the use of this system. Use at your own risk.
