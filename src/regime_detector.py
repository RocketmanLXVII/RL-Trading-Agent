import pandas as pd
import numpy as np
import os
from hmmlearn.hmm import GaussianHMM
import matplotlib.pyplot as plt
import seaborn as sns
from config import Config

class RegimeDetector:
    def __init__(self):
        self.n_components = Config.HMM_N_COMPONENTS
        self.n_iter = Config.HMM_N_ITER
        self.seed = Config.HMM_SEED
        self.model = None

    def load_data(self):
        """Loads train, val, test datasets."""
        train = pd.read_csv(os.path.join(Config.DATA_DIR, "train.csv"), index_col=0, parse_dates=True)
        val = pd.read_csv(os.path.join(Config.DATA_DIR, "validation.csv"), index_col=0, parse_dates=True)
        test = pd.read_csv(os.path.join(Config.DATA_DIR, "test.csv"), index_col=0, parse_dates=True)
        return train, val, test

    def fit(self, train_df):
        """Fits GaussianHMM on Returns and Volatility from Training Set."""
        print("Fitting HMM on Training Data...")
        # We use Log Returns and Volatility as features for regime detection
        X_train = train_df[['log_ret', 'volatility']].values
        
        # Check for NaNs/Inf just in case
        if np.any(np.isnan(X_train)) or np.any(np.isinf(X_train)):
             print("Warning: NaNs or Infs found in training data. Filling with 0.")
             X_train = np.nan_to_num(X_train)

        self.model = GaussianHMM(
            n_components=self.n_components, 
            covariance_type=Config.HMM_COVARIANCE_TYPE, 
            n_iter=self.n_iter,
            random_state=self.seed,
            verbose=True
        )
        self.model.fit(X_train)
        print("HMM Fit Complete.")
        
        # Print stats to understand regimes
        print("\nRegime Stats (Means):")
        print(self.model.means_)
        print("\nRegime Stats (Covars - Diagonals):")
        for i in range(self.n_components):
            print(f"Regime {i}: {np.diag(self.model.covars_[i])}")

    def predict(self, df):
        """Predicts regimes for a given DataFrame."""
        if self.model is None:
            raise ValueError("Model not fitted yet.")
            
        X = df[['log_ret', 'volatility']].values
        X = np.nan_to_num(X) # Safe handle
        hidden_states = self.model.predict(X)
        df['regime'] = hidden_states
        return df

    def save_data(self, train, val, test):
        """Overwrites CSVs with new 'regime' column."""
        train.to_csv(os.path.join(Config.DATA_DIR, "train.csv"))
        val.to_csv(os.path.join(Config.DATA_DIR, "validation.csv"))
        test.to_csv(os.path.join(Config.DATA_DIR, "test.csv"))
        print("\nUpdated datasets with 'regime' column saved.")

    def plot_regimes(self, df, title="Market Regimes"):
        """Plots the price series colored by regime."""
        df = df.copy()
        df['Close'] = df['Close'] # Just ensuring access
        
        sns.set_style("darkgrid")
        plt.figure(figsize=(15, 8))
        
        # Create a subplot for Price and Volatility
        ax1 = plt.subplot(2, 1, 1)
        
        # Scatter plot for regimes (coloring points)
        # We map regimes to colors
        cmap = sns.color_palette("bright", self.n_components)
        
        dates = df.index
        price = df['Close'].values
        regimes = df['regime'].values
        
        for i in range(self.n_components):
            mask = regimes == i
            ax1.scatter(dates[mask], price[mask], label=f"Regime {i}", s=10, c=[cmap[i]])
            
        ax1.set_title(f"{title} - Price by Regime")
        ax1.legend()
        
        # Plot Log Returns or Volatility for context
        ax2 = plt.subplot(2, 1, 2, sharex=ax1)
        for i in range(self.n_components):
            mask = regimes == i
            ax2.scatter(dates[mask], df['volatility'][mask], label=f"Regime {i}", s=10, c=[cmap[i]])
            
        ax2.set_title(f"{title} - Volatility by Regime")
        ax2.set_ylabel("Volatility (Normalized)")
        
        os.makedirs("plots", exist_ok=True)
        filename = f"plots/regimes_{title.lower().replace(' ', '_')}.png"
        plt.savefig(filename)
        print(f"Plot saved to {filename}")
        plt.close()

def main():
    detector = RegimeDetector()
    
    # 1. Load
    train, val, test = detector.load_data()
    
    # 2. Fit (ONLY on Train)
    detector.fit(train)
    
    # 3. Predict on all
    train = detector.predict(train)
    val = detector.predict(val)
    test = detector.predict(test)
    
    # 4. Save
    detector.save_data(train, val, test)
    
    # 5. Plot (Visualize Validation Set to see out-of-sample stability)
    detector.plot_regimes(train, title="Train Regimes")
    detector.plot_regimes(val, title="Validation Regimes")
    detector.plot_regimes(test, title="Test Regimes")

if __name__ == "__main__":
    main()
