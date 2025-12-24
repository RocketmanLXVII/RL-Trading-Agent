# Deployment Contract
**Status:** ACTIVE
**System:** Risk-Aware RL Trading Agent (v2.0 - Final)

## 1. Operational Mandates
The system is authorized to operate ONLY under the following conditions:

### A. Execution Schedule
*   **Frequency:** Daily Checks, Weekly Rebalancing implied by inertia.
*   **Timing:** Market Close (Estimated using adjusted Close prices).
*   **Gating:** NO TRADES allowed if signal delta < 10% (`Config.TRADE_THRESHOLD`).

### B. Risk Boundaries
*   **Max Drawdown:** 10.0%. If breached, the system MUST Halt and Liquidate to Cash.
*   **Leverage:** CAP at 1.0x. No margin usage allowed.
*   **Drift:** Automatic Halt if `DriftMonitor` detects Out-of-Distribution regime.

### C. Fallback Protocol
In event of:
1.  Data Feed Failure
2.  Model Inference Error
3.  Risk Limit Breach
**Action:** DEFAULT TO CASH (Risk Free Rate).

## 2. Immutable Logic
The following logic blocks are FROZEN and must not be modified hot:
*   `TradingEnv.step`: Execution gating logic.
*   `RiskShield.step`: Action clamping logic.
*   `DriftMonitor.detect`: Regime shift detection.

## 3. Deployment Verification
Before every run, the system must:
1.  Load `config/production.yaml`.
2.  Verify Model Checksum (Best Agent).
3.  Check Disk Space / Log Write Access.
