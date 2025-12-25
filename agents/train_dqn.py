

import os
import sys
import argparse
import numpy as np
import random
import torch
from pathlib import Path

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import yaml

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.cloud_alloc_env import CloudAllocEnv


def set_random_seeds(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path='experiments/config.yaml'):
    """Load configuration from YAML file."""
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def train_dqn(total_timesteps=100000, seed=42, config_path='experiments/config.yaml'):
    
    # Set random seeds
    set_random_seeds(seed)
    
    # Load configuration
    config = load_config(config_path)
    env_config = config.get('environment', {})
    dqn_config = config.get('dqn', {})
    
    # Create directories
    os.makedirs('logs/dqn', exist_ok=True)
    os.makedirs('models/dqn', exist_ok=True)
    
    print("=" * 60)
    print("Training DQN Agent for Cloud Resource Allocation")
    print("=" * 60)
    print(f"Total timesteps: {total_timesteps}")
    print(f"Random seed: {seed}")
    print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print("=" * 60)
    
    # Create environment
    def make_env():
        env = CloudAllocEnv(
            total_cpu=env_config.get('total_cpu', 100.0),
            total_memory=env_config.get('total_memory', 100.0),
            max_queue_size=env_config.get('max_queue_size', 5),
            max_timesteps=env_config.get('max_timesteps', 100),
            task_arrival_prob=env_config.get('task_arrival_prob', 0.3),
            reward_weights=env_config.get('reward_weights', None)
        )
        env = Monitor(env, filename='logs/dqn/train_monitor.csv', allow_early_resets=True)
        return env
    
    env = make_env()
    
    # Create evaluation environment
    eval_env = make_env()
    
    # DQN hyperparameters
    learning_rate = dqn_config.get('learning_rate', 1e-3)
    buffer_size = dqn_config.get('buffer_size', 50000)
    learning_starts = dqn_config.get('learning_starts', 1000)
    batch_size = dqn_config.get('batch_size', 32)
    gamma = dqn_config.get('gamma', 0.99)
    target_update_interval = dqn_config.get('target_update_interval', 1000)
    exploration_fraction = dqn_config.get('exploration_fraction', 0.1)
    exploration_final_eps = dqn_config.get('exploration_final_eps', 0.05)
    
    print("\nDQN Hyperparameters:")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Buffer size: {buffer_size}")
    print(f"  Batch size: {batch_size}")
    print(f"  Gamma: {gamma}")
    print(f"  Target update interval: {target_update_interval}")
    print("=" * 60)
    
    # Create DQN model
    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        learning_starts=learning_starts,
        batch_size=batch_size,
        gamma=gamma,
        target_update_interval=target_update_interval,
        exploration_fraction=exploration_fraction,
        exploration_final_eps=exploration_final_eps,
        verbose=1,
        tensorboard_log="logs/dqn/tensorboard/",
        seed=seed
    )
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path='models/dqn/',
        name_prefix='dqn_cloud_alloc'
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='models/dqn/',
        log_path='logs/dqn/',
        eval_freq=5000,
        deterministic=True,
        render=False,
        n_eval_episodes=10
    )
    
    # Train the agent
    print("\nStarting training...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, eval_callback],
        log_interval=100
    )
    
    # Save final model
    model.save("models/dqn/dqn_final")
    print("\nTraining completed!")
    print(f"Model saved to: models/dqn/dqn_final")
    print(f"Logs saved to: logs/dqn/")
    print("=" * 60)
    
    env.close()
    eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train DQN agent for cloud allocation')
    parser.add_argument('--timesteps', type=int, default=100000,
                       help='Total training timesteps (default: 100000)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--config', type=str, default='experiments/config.yaml',
                       help='Path to config file (default: experiments/config.yaml)')
    
    args = parser.parse_args()
    
    train_dqn(total_timesteps=args.timesteps, seed=args.seed, config_path=args.config)
