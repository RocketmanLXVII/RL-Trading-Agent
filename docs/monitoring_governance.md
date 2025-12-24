# Monitoring & Governance Framework
**System:** RL Trading Agent v2.0

## 1. Daily Metrics (Critical)
The following metrics must be computed and logged daily:
*   **Exposure:** Net/Gross exposure (Limit: 1.0).
*   **Turnover:** Daily Traded Value / Portfolio Value.
*   **Drawdown:** Peak-to-Trough decline (Limit: 10%).
*   **Drift Score:** Kullback-Leibler divergence or equivalent metric from DriftMonitor.

## 2. Weekly Review
*   **Net PnL:** Attribution (Alpha vs Market Beta).
*   **Trade Count:** Number of executed trades vs Gated trades.
*   **Regime Classification:** Bull vs Bear vs Choppy.

## 3. Hard Shutdown Rules (Kill Switch)
Immediate manual or manual intervention required if:
1.  **Drawdown > 9.5%** (Warning Zone).
2.  **Daily Turnover > 20%** (Execution Anomaly).
3.  **Drift Score > Threshold** (Model Obsolescence).
4.  **Performance Deviation:** -5% vs Benchmark over 1 month.

## 4. Governance
*   **Policy Update:** No updates permitted without full retraining and validation cycle.
*   **Parameter Tweaks:** Forbidden. `production.yaml` is the source of truth.
