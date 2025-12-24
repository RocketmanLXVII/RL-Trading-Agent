# Smart Defensive Equity Overlay (v1.0-final)

**Status:** DEPLOYED / FROZEN  
**Date:** 2025-12-24  
**License:** MIT

A production-grade algorithmic trading system designed for **Capital Preservation** and **Opportunistic Participation** in volatile markets. The system wraps a pre-trained PPO agent in a hardened Execution & Risk Layer, ensuring strict drawdown control and regime-aware exposure.

---

## 📊 Performance Snapshot (Post-Crisis 2018–2023)

### 1. Equity Growth vs. Drawdown Control
The system delivers **6.48% Annualized Return** while capping Max Drawdown at **-10.12%**, successfully navigating the 2020 COVID crash and 2022 Bear Market.

![Equity Curve](plots/final/equity_curve_validation.png)
![Drawdown](plots/final/drawdown_validation.png)

### 2. Intelligent Exposure (The Risk Dial)
DriftMonitor dynamically adjusts exposure based on market stationarity.
*   **Green:** Full Exposure
*   **Yellow:** Half Exposure
*   **Red:** Cash Safety

![Exposure Dynamics](plots/final/exposure_vs_time_validation.png)
![Drift Distribution](plots/final/drift_bucket_distribution_validation.png)

---

## 🏗 System Architecture

### 1. Policy (Frozen)
*   **Model:** `best_risk_aware_agent` (PPO)
*   **Input:** Log Returns, Volatility, RSI (Stationary Features only)

### 2. Execution Layer (Stabilized)
*   **Turnover Brake:** 3.0% Trade Threshold (Filters noise)
*   **Signal Gating:** 10.0% Confidence Threshold
*   **Batching:** Weekly rebalancing cadence

### 3. Safety Core
*   **Risk Shield:** Hard-stop at -10% Drawdown.
*   **Drift Monitor:** OOD Detection -> Exposure Caps (1.0 / 0.5 / 0.0).

---

## 🚀 Usage

### 1. Installation
```bash
git clone <repo_url>
cd rl-trading-agent
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Production System
Execute the strategy on the latest data (Paper Trading / Next Day Mode):
```bash
python src/deploy.py --mode production
```

### 3. Verify Validation Results
Reproduce the frozen performance metrics:
```bash
python src/deploy.py --mode validation --save-plots
```

---

## 📂 Repository Structure
```
├── config/
│   └── production.yaml       # LOCKED Configuration
├── models/
│   └── best_risk_aware_agent # Frozen Policy
├── src/
│   ├── deploy.py             # Main Entry Point
│   ├── trading_env.py        # Optimized Execution Logic
│   └── risk_shield.py        # Safety Layer
├── plots/
│   └── final/                # Certified Performance Plots
└── docs/                     # Detailed Documentation
```
