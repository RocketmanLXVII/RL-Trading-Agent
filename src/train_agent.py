import argparse
import os
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from src.trading_env import TradingEnv
from src.risk_shield import RiskShieldEnv # New Import
from src.config import Config

def train(args):
    print(f"--- Starting Training Run '{args.run_name}' ---")
    print(f"Asset: {args.asset}")
    print(f"Range: {args.train_start} to {args.train_end}")
    print(f"Timesteps: {args.timesteps}")
    print(f"RiskFreeRate: {Config.RISK_FREE_RATE}")
    
    # 1. Load Data
    # We load the full train.csv but we should filter by date if requested.
    # Current data_processor splits into train/val/test files.
    # We will use 'train.csv' as the base, assuming it covers the requested range 
    # OR we load all and slice.
    # Let's verify what data we have. Config.DATA_DIR has split files.
    # To be safe for "Full Retraining" (2010-2018), we might need to concat or just use train.csv if it matches.
    # Config says TRAIN_SPLIT 0.6 of 2010-2023. 
    # 2010 to 2018 is roughly 60%. So train.csv is likely the correct dataset.
    
    df = pd.read_csv(os.path.join(Config.DATA_DIR, "train.csv"), index_col=0, parse_dates=True)
    
    # Filter by date if args provided (optional safety)
    if args.train_start and args.train_end:
        df = df.loc[args.train_start:args.train_end]
    
    print(f"Training Data Shape: {df.shape}")
    
    # 2. Setup Env
    def make_env():
        env = TradingEnv(df)
        if args.risk_shield == "on":
            print("Enabling RiskShield in Training Environment...")
            env = RiskShieldEnv(env, max_drawdown_limit=0.10)
        return env
        
    env = DummyVecEnv([make_env])
    
    # 3. Setup Model
    if args.load_model and os.path.exists(args.load_model):
        print(f"Loading pretrained model from {args.load_model}")
        model = PPO.load(args.load_model, env=env, 
                        learning_rate=Config.LEARNING_RATE,
                        gamma=Config.GAMMA,
                        gae_lambda=Config.GAE_LAMBDA,
                        clip_range=Config.CLIP_RANGE,
                        ent_coef=Config.ENTROPY_COEF,
                        tensorboard_log=args.logdir,
                        device="auto")
    else:
        print("Creating new PPO model")
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=Config.LEARNING_RATE,
            gamma=Config.GAMMA,
            gae_lambda=Config.GAE_LAMBDA,
            clip_range=Config.CLIP_RANGE,
            ent_coef=Config.ENTROPY_COEF,
            seed=args.seed,
            tensorboard_log=args.logdir,
            device="auto"
        )
    
    # Reset Num Timesteps if loading? 
    # Usually we want to continue. Stable Baselines handles this mostly but total_timesteps in learn() is "more steps".
    # So if we ask for 3M, it will do 3M MORE steps.

    
    # 4. Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=100000, 
        save_path=os.path.dirname(args.save_path),
        name_prefix=args.run_name
    )
    
    # 5. Train
    model.learn(
        total_timesteps=args.timesteps, 
        callback=checkpoint_callback,
        tb_log_name=args.run_name
    )
    
    # 6. Save Final
    model.save(args.save_path)
    print(f"Model saved to {args.save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", type=str, default="SPY")
    parser.add_argument("--train_start", type=str, default="2010-01-01")
    parser.add_argument("--train_end", type=str, default="2018-12-31")
    parser.add_argument("--timesteps", type=int, default=1000000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logdir", type=str, default="logs")
    parser.add_argument("--save_path", type=str, default="models/ppo_final.zip")
    parser.add_argument("--run_name", type=str, default="ppo_reward_scaled")
    parser.add_argument("--load_model", type=str, default=None, help="Path to pretrained model to continue training")
    parser.add_argument("--risk_shield", type=str, default="off", choices=["on", "off"], help="Wrap env in RiskShield")
    parser.add_argument("--env", type=str, default="trading_env", help="Environment ID (ignored, strictly for CLI compat)")
    parser.add_argument("--agent_name", type=str, help="Alias for run_name")
    
    args = parser.parse_args()
    
    if args.agent_name:
        args.run_name = args.agent_name
    
    # Ensure dirs
    os.makedirs(args.logdir, exist_ok=True)
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    
    train(args)
