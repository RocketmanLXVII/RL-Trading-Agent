import numpy as np

class RiskEngine:
    def __init__(self, history_size=252):
        self.history_size = history_size
        self.returns_buffer = []
        
    def reset(self):
        self.returns_buffer = []

    def update(self, step_return):
        """Adds a new return observation to the buffer."""
        self.returns_buffer.append(step_return)
        if len(self.returns_buffer) > self.history_size:
            self.returns_buffer.pop(0)

    def calculate_volatility(self, window=20):
        """Calculates annualized volatility of the last 'window' returns."""
        if len(self.returns_buffer) < 2:
            return 0.0
            
        recent_returns = self.returns_buffer[-window:]
        std = np.std(recent_returns, ddof=1) # Sample std deviation
        # annualized assuming daily returns
        return std * np.sqrt(252)

    def calculate_downside_volatility(self, window=252):
        """
        Calculates annualized downside volatility (Sortino denominator).
        Uses the full history buffer by default (or window).
        """
        if len(self.returns_buffer) < 2:
            return 0.0
            
        # Use full buffer or window
        rets = np.array(self.returns_buffer[-window:])
        
        # Downside Logic: Standard Sortino uses Target Return (often 0 or RFR).
        # We use 0.0 here.
        # Downside Deviation = sqrt(mean(min(0, r - target)^2))
        
        downside_sq = np.minimum(0, rets)**2
        semi_variance = np.mean(downside_sq)
        
        return np.sqrt(semi_variance) * np.sqrt(252)

    def calculate_cvar(self, alpha=0.05):
        """
        Calculates Conditional Value at Risk (CVaR) at alpha level.
        Returns the negative mean of the worst alpha% returns (positive value for risk).
        """
        if len(self.returns_buffer) < 20: # Need some data for quantiles
            return 0.0
            
        returns = np.array(self.returns_buffer)
        cutoff_index = int(len(returns) * alpha)
        if cutoff_index == 0:
            cutoff_index = 1
            
        sorted_returns = np.sort(returns)
        worst_returns = sorted_returns[:cutoff_index]
        
        cvar = -np.mean(worst_returns)
        return cvar

    def calculate_drawdown(self, current_val, peak_val):
        """Simple helper for consistency."""
        if peak_val <= 0: return 0.0
        return (peak_val - current_val) / peak_val
