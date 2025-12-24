import unittest
import numpy as np
from src.risk_engine import RiskEngine

class TestRiskEngine(unittest.TestCase):
    def setUp(self):
        self.engine = RiskEngine(history_size=100)

    def test_volatility(self):
        # Create a synthetic series of returns
        # alternating +1%, -1%
        returns = [0.01, -0.01] * 50
        for r in returns:
            self.engine.update(r)
            
        vol = self.engine.calculate_volatility(window=100)
        # Std dev of {0.01, -0.01} is 0.01
        expected_vol = 0.01 * np.sqrt(252)
        
        print(f"Calculated Vol: {vol:.4f}, Expected: {expected_vol:.4f}")
        self.assertAlmostEqual(vol, expected_vol, places=2)

    def test_cvar(self):
        # Create returns: -5%, -4%, ... uniform distribution
        returns = np.linspace(-0.10, 0.10, 100) # 100 points
        # Worst 5% are -0.10, -0.098, -0.096, -0.094, -0.092 roughly
        for r in returns:
            self.engine.update(r)
            
        cvar_95 = self.engine.calculate_cvar(alpha=0.05)
        
        # Exact check
        # alpha=0.05 of 100 items is 5 items.
        worst_5 = returns[:5]
        expected_cvar = -np.mean(worst_5)
        
        print(f"Calculated CVaR: {cvar_95:.4f}, Expected: {expected_cvar:.4f}")
        self.assertAlmostEqual(cvar_95, expected_cvar, places=4)

    def test_empty_handling(self):
        vol = self.engine.calculate_volatility()
        cvar = self.engine.calculate_cvar()
        self.assertEqual(vol, 0.0)
        self.assertEqual(cvar, 0.0)

if __name__ == '__main__':
    unittest.main()
