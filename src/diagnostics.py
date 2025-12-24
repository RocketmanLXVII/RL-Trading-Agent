import numpy as np
import pandas as pd
from src.config import Config

class DriftMonitor:
    """
    Axis 5: Evaluation, Diagnostics & Governance
    Monitors live feature distributions against a reference (training) set.
    """
    
    def __init__(self, reference_data=None):
        self.stats = {}
        self.threshold = 4.0 # Sigma threshold for alerting
        if reference_data is not None:
            self.fit(reference_data)
            
    def fit(self, df):
        """
        Learns the distribution (Mean, Std) of the reference data.
        """
        # Select numeric features only
        cols = df.select_dtypes(include=[np.number]).columns
        # Filter for known feature pillars to avoid fitting on 'Date' or ID cols
        # We assume the DF passed is the Feature DF used in Env
        
        self.stats = {
            'mean': df[cols].mean(),
            'std': df[cols].std()
        }
        print(f"DriftMonitor fitted on {len(df)} rows. Tracking {len(cols)} features.")
        return self
        
    def check_drift(self, recent_data):
        """
        Checks if the recent_data (DataFrame or Series) deviates significantly 
        from the reference distribution.
        
        Returns:
            dict: {feature: z_score, ..., 'is_drifting': bool}
        """
        if not self.stats:
            raise ValueError("DriftMonitor not fitted yet.")
            
        if isinstance(recent_data, pd.Series):
            recent_data = recent_data.to_frame().T
            
        # 1. Compute Z-Scores
        # We look at the MEAN of the recent batch (usually 1 row for live, or window for batch)
        current_mean = recent_data[self.stats['mean'].index].mean()
        
        z_scores = (current_mean - self.stats['mean']) / (self.stats['std'] + 1e-8)
        
        # 2. Check Thresholds
        drifting_feats = z_scores[np.abs(z_scores) > self.threshold]
        is_drifting = len(drifting_feats) > 0
        
        result = z_scores.to_dict()
        result['is_drifting'] = is_drifting
        result['drifting_features'] = drifting_feats.index.tolist()
        result['max_sigma'] = np.abs(z_scores).max()
        
        return result
        
    def get_safety_multiplier(self, drift_result):
        """
        Returns an Execution Scalar (0.0 to 1.0) based on drift severity.
        
        Buckets (based on max_sigma):
        - GREEN  (< 2.0):       1.0 (Full Exposure)
        - YELLOW (2.0 - 4.0):   0.5 (Reduced Exposure)
        - RED    (>= 4.0):      0.0 (Hard Stop)
        """
        max_sigma = drift_result.get('max_sigma', 0.0)
        
        if max_sigma < 2.0:
            return 1.0
        elif max_sigma < 4.0:
            return 0.5
        else:
            return 0.0
