# Step 1: Problem Formulation

## 1. Trading Objective

The goal of the agent is to maximize risk-adjusted returns over a trading horizon $T$, while strictly adhering to risk constraints. Unlike a traditional RL agent that might only maximize cumulative rewards, our "Risk-Aware" agent explicitly incorporates risk penalties into its objective function.

### Mathematical Objective
The agent seeks to maximize the expected sum of discounted rewards:

$$ J(\pi) = \mathbb{E}_{\tau \sim \pi} \left[ \sum_{t=0}^{T} \gamma^t R(s_t, a_t) \right] $$

Where $R(s_t, a_t)$ is a **Risk-Adjusted Reward Function**, defined not just by raw profit but by volatility and drawdown penalties.

### The Reward Function $R_t$
$$ R_t = r_t - \lambda_{vol} \cdot \sigma_t - \lambda_{drawdown} \cdot DD_t $$

Where:
- $r_t$: Log return at step $t$.
- $\sigma_t$: Rolling volatility estimate.
- $DD_t$: Current drawdown from peak.
- $\lambda$: Penalty coefficients (hyperparameters).

---

## 2. Risk Constraints

We impose soft and hard constraints on the agent's behavior.

### A. Drawdown Constraint
The Maximum Drawdown (MDD) over the trading period should ideally not exceed a pre-defined threshold $D_{max}$ (e.g., 20%).
$$ MDD = \max_{t \in [0, T]} \left( \frac{P_{peak, t} - P_t}{P_{peak, t}} \right) $$

### B. Conditional Value at Risk (CVaR)
We monitor the tail risk. The agent should minimize the expected loss in the worst $\alpha\%$ of cases (e.g., $\alpha=0.05$).
$$ CVaR_{\alpha} = \mathbb{E}[L \mid L \ge VaR_{\alpha}] $$
where $L$ is the loss distribution.

---

## 3. Evaluation Metrics

To certify "production-quality" performance, we use standard industry quantitative metrics.

| Metric | Definition | Purpose |
| :--- | :--- | :--- |
| **Cumulative Return** | Total percentage gain/loss | Baseline profitability check. |
| **Sharpe Ratio** | $\frac{E[R_p - R_f]}{\sigma_p}$ | Risk-adjusted return (volatility-based). |
| **Sortino Ratio** | $\frac{E[R_p - R_f]}{\sigma_{downside}}$ | Risk-adjusted return (downside deviation only). |
| **Max Drawdown** | (Peak - Trough) / Peak | Worst-case historical loss. |
| **Calmar Ratio** | Annualized Return / Max Drawdown | Return per unit of drawdown risk. |
| **Volatility** | Standard deviation of returns | Stability measure. |
| **Win Rate** | $\%$ of trades with profit $> 0$ | Hit rate check. |

---

## 4. Environment & Action Space (Preliminary)

- **Action Space**: Discrete or Continuous.
  - Discrete: $\{ -1 (Short), 0 (Flat), 1 (Long) \}$
  - Continuous: $[-1, 1]$ representing portfolio allocation weights.
- **State Space**:
  - Market Features: Returns, Volatility, Momentum, etc.
  - Account State: Current Position, Unrealized PnL, Current Drawdown.
  - Regime: HMM-inferred market regime (Bull, Bear, Sideways).

---

## 5. Next Steps
Move to **Step 2: Data Collection & Preprocessing** to build the dataset required to train this agent.
