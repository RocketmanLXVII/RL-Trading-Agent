import os
import numpy as np
import pandas as pd
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from src.trading_env import TradingEnv
from src.config import Config

def make_env(df, rank, seed=0):
    """
    Utility function for multiprocessed env.
    :param df: DataFrame for the environment
    :param rank: index of the subprocess
    :param seed: the initial seed for RNG
    """
    def _init():
        env = TradingEnv(df)
        env.reset(seed=seed + rank)
        return env
    return _init

def train():
    print("Loading Training Data...")
    train_df = pd.read_csv(os.path.join(Config.DATA_DIR, "train.csv"), index_col=0, parse_dates=True)
    
    # Ensure no NaNs
    if train_df.isnull().values.any():
        print("Warning: NaNs found in training data. Filling with ffill/bfill.")
        train_df = train_df.ffill().bfill()

    print(f"Training Data Shape: {train_df.shape}")

    # Create the Vectorized Environment
    # SB3 requires a vectorized environment for PPO
    env = DummyVecEnv([make_env(train_df, 0, Config.RANDOM_SEED)])

    # Setup PPO Agent
    # Hyperparameters from Config
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=Config.LEARNING_RATE,
        gamma=Config.GAMMA,
        gae_lambda=Config.GAE_LAMBDA,
        clip_range=Config.CLIP_RANGE,
        ent_coef=Config.ENTROPY_COEF,
        seed=Config.RANDOM_SEED,
        tensorboard_log=Config.LOGS_DIR,
        device="auto" # use GPU if available
    )

    print("Starting Training...")
    print(f"PPO Hyperparams: LR={Config.LEARNING_RATE}, Gamma={Config.GAMMA}")

    # Checkpoint Callback
    checkpoint_callback = CheckpointCallback(
        save_freq=10000, 
        save_path=Config.MODELS_DIR,
        name_prefix="ppo_trading"
    )

    # Train
    # Just a short run for now to verify setup? Or full run?
    # User asked for "RL algorithm setup", Step 8 is "Training procedure".
    # I will verify it runs for a few steps here in this script, or keep it ready for Step 8.
    # The user asked to "Configure PPO... Set random seeds...".
    # I'll create the script but maybe not run a full training session yet.
    # I'll add a flag for 'dry_run'.
    
    TIMESTEPS = 100_000 # Example default
    model.learn(total_timesteps=TIMESTEPS, callback=checkpoint_callback)
    
    print("Training Complete.")
    final_model_path = os.path.join(Config.MODELS_DIR, "ppo_trading_final")
    model.save(final_model_path)
    print(f"Model saved to {final_model_path}")

if __name__ == "__main__":
    # Create directories
    os.makedirs(Config.MODELS_DIR, exist_ok=True)
    os.makedirs(Config.LOGS_DIR, exist_ok=True)
    
    train()
