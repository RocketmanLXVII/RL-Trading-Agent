import os
import pandas as pd
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from src.trading_env import TradingEnv
from src.config import Config

class WalkForwardTrainer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = self._load_data()
        self.models_dir = os.path.join(Config.MODELS_DIR, "walk_forward")
        os.makedirs(self.models_dir, exist_ok=True)

    def _load_data(self):
        # We load the full dataset (Train + Val + Test combined effectively for the simulation)
        # Actually, we should probably concatenate them or just load the raw if available.
        # But our processor split them. Let's load all and concat to reconstruct the timeline.
        
        # Simpler: Re-download or just use the largest available chunk (Train + Val + Test)
        # Since we want to simulate the *whole* timeline 2010-2023.
        # Let's concat the splits we made in Step 2.
        train = pd.read_csv(os.path.join(Config.DATA_DIR, "train.csv"), index_col=0, parse_dates=True)
        val = pd.read_csv(os.path.join(Config.DATA_DIR, "validation.csv"), index_col=0, parse_dates=True)
        test = pd.read_csv(os.path.join(Config.DATA_DIR, "test.csv"), index_col=0, parse_dates=True)
        
        full_df = pd.concat([train, val, test]).sort_index()
        # Ensure no duplicates
        full_df = full_df[~full_df.index.duplicated(keep='first')]
        
        # Handle NaNs from concatenation? Should be fine as they were clean.
        if full_df.isnull().values.any():
            full_df = full_df.ffill().bfill()
            
        print(f"Full Dataset for Walk-Forward: {full_df.shape}")
        return full_df

    def make_env(self, df):
        return DummyVecEnv([lambda: TradingEnv(df)])

    def train_loop(self):
        """
        Expanding Window Walk-Forward.
        1. Start with initial_size.
        2. Train.
        3. Predict next step_size (Validation/Test).
        4. Expand window by step_size.
        5. Repeat.
        """
        n_rows = len(self.df)
        initial_size = Config.WF_INITIAL_TRAIN_SIZE
        step_size = Config.WF_TEST_SIZE
        
        current_end = initial_size
        
        window_id = 0
        
        while current_end < n_rows:
            window_id += 1
            print(f"\n=== Walk-Forward Window {window_id} ===")
            
            # Define Train Data
            train_df = self.df.iloc[:current_end]
            train_end_date = train_df.index[-1].date()
            print(f"Training Range: {train_df.index[0].date()} -> {train_end_date} ({len(train_df)} rows)")
            
            # Setup Agent
            env = self.make_env(train_df)
            model = PPO(
                "MlpPolicy",
                env,
                verbose=0, # Reduce noise
                learning_rate=Config.LEARNING_RATE,
                gamma=Config.GAMMA,
                gae_lambda=Config.GAE_LAMBDA,
                clip_range=Config.CLIP_RANGE,
                ent_coef=Config.ENTROPY_COEF,
                seed=Config.RANDOM_SEED,
                device="auto"
            )
            
            # Train
            print(f"Training for {Config.WF_TIMESTEPS_PER_STEP} steps...")
            model.learn(total_timesteps=Config.WF_TIMESTEPS_PER_STEP)
            
            # Save
            model_name = f"ppo_wf_w{window_id}_{train_end_date}"
            save_path = os.path.join(self.models_dir, model_name)
            model.save(save_path)
            print(f"Saved model to {save_path}.zip")
            
            # Move window
            current_end += step_size
            
            # Check for termination
            if current_end > n_rows:
                break
                
        print("\nWalk-Forward Training Complete.")

if __name__ == "__main__":
    trainer = WalkForwardTrainer(Config.DATA_DIR)
    trainer.train_loop()
