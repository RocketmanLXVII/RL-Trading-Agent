import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.trading_env import TradingEnv
from src.config import Config

class JitteryAgent:
    def predict(self, obs, deterministic=True):
        # Return alternating +1, -1
        # We need a state to flip. But predict is stateless essentially unless we cheat.
        # Let's just use random for now, or simple toggle based on step counter if we had access.
        # We can just iterate externally.
        return [1.0], None

def main():
    # Load Data
    df = pd.read_csv("data/test.csv", index_col=0, parse_dates=True)
    env = TradingEnv(df)
    
    obs, _ = env.reset()
    actions = []
    exposures = []
    regimes = []
    
    # Run loop
    for i in range(200):
        # Jittery Action: Flip every 10 steps
        action = 1.0 if (i // 10) % 2 == 0 else -1.0
        
        # Inject into env
        # Note: Step takes [action]
        obs, reward, terminated, truncated, info = env.step([action])
        
        actions.append(action)
        exposures.append(info['reward_components']['exposure'] * np.sign(info['reward_components']['exposure'] if env.position > 0 else -1)) 
        # Wait, exposure in reward_components is abs(). We want signed.
        # Let's look at env.position directly? Or assume exposure sign.
        # Re-read env: `exposure` is abs(position * price / total_value).
        # We want to see the smoothing direction.
        # Let's calculate signed exposure manually from info if possible, or trust abs if we flip 0 and 1.
        # Let's flip between 1.0 and 0.0 to see damping clearer on positive side.
        
        regimes.append(info['reward_components']['regime'])
        
        if terminated: break
        
    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(actions[:200], label='Strategic Target (Action)', drawstyle='steps-post', alpha=0.5)
    plt.plot(exposures[:200], label='Realized Exposure (Smoothed)', linewidth=2)
    plt.title("Execution Layer Verification: Target vs Realized")
    plt.legend()
    plt.grid(True)
    plt.savefig("plots/execution_verification.png")
    print("Verification plot saved to plots/execution_verification.png")

if __name__ == "__main__":
    main()
