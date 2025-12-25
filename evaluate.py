

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import random
import torch
import yaml

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from envs.cloud_alloc_env import CloudAllocEnv
from agents.baselines import FirstFitAllocator, GreedyAllocator


def set_random_seeds(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(config_path='experiments/config.yaml'):
    """Load configuration from YAML file."""
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def evaluate_agent(agent, env, n_episodes=100, agent_name="Agent"):
    
    print(f"Evaluating {agent_name}...")
    
    all_rewards = []
    all_latencies = []
    all_throughputs = []
    all_cpu_utils = []
    all_mem_utils = []
    all_sla_violations = []
    all_dropped_tasks = []
    
    for ep in range(n_episodes):
        obs, info = env.reset()  # Gymnasium returns (obs, info)
        done = False
        episode_reward = 0
        
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            episode_reward += reward
        
        # Collect metrics
        all_rewards.append(episode_reward)
        all_latencies.append(info['avg_latency'])
        
        # Throughput: tasks per timestep
        throughput = info['completed_tasks'] / env.max_timesteps
        all_throughputs.append(throughput)
        
        all_cpu_utils.append(info['cpu_utilization'])
        all_mem_utils.append(info['mem_utilization'])
        all_sla_violations.append(info['sla_violations'])
        all_dropped_tasks.append(info['dropped_tasks'])
    
    # Aggregate metrics
    metrics = {
        'agent_name': agent_name,
        'mean_reward': np.mean(all_rewards),
        'std_reward': np.std(all_rewards),
        'mean_latency': np.mean(all_latencies),
        'std_latency': np.std(all_latencies),
        'mean_throughput': np.mean(all_throughputs),
        'std_throughput': np.std(all_throughputs),
        'mean_cpu_util': np.mean(all_cpu_utils),
        'std_cpu_util': np.std(all_cpu_utils),
        'mean_mem_util': np.mean(all_mem_utils),
        'std_mem_util': np.std(all_mem_utils),
        'mean_sla_violations': np.mean(all_sla_violations),
        'std_sla_violations': np.std(all_sla_violations),
        'mean_dropped_tasks': np.mean(all_dropped_tasks),
        'std_dropped_tasks': np.std(all_dropped_tasks),
        'all_rewards': all_rewards,
        'all_latencies': all_latencies,
        'all_throughputs': all_throughputs,
        'all_cpu_utils': all_cpu_utils,
        'all_mem_utils': all_mem_utils
    }
    
    return metrics


def plot_metrics_comparison(results, save_dir='plots'):
    """Generate comparison plots for all agents."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 8)
    
    agent_names = [r['agent_name'] for r in results]
    
    # 1. Bar chart comparison of key metrics
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Agent Performance Comparison', fontsize=16, fontweight='bold')
    
    metrics_to_plot = [
        ('mean_reward', 'Cumulative Reward', 0, 0),
        ('mean_latency', 'Average Task Latency', 0, 1),
        ('mean_throughput', 'Throughput (tasks/timestep)', 0, 2),
        ('mean_cpu_util', 'CPU Utilization', 1, 0),
        ('mean_mem_util', 'Memory Utilization', 1, 1),
        ('mean_sla_violations', 'SLA Violations', 1, 2)
    ]
    
    for metric_key, metric_label, row, col in metrics_to_plot:
        ax = axes[row, col]
        values = [r[metric_key] for r in results]
        errors = [r[f'std_{metric_key.split("_", 1)[1]}'] for r in results]
        
        bars = ax.bar(agent_names, values, yerr=errors, capsize=5, alpha=0.7)
        ax.set_ylabel(metric_label)
        ax.set_title(metric_label)
        ax.tick_params(axis='x', rotation=45)
        
        # Color bars
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(bars)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/metrics_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {save_dir}/metrics_comparison.png")
    plt.close()
    
    # 2. Latency distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    for result in results:
        ax.hist(result['all_latencies'], bins=20, alpha=0.5, label=result['agent_name'])
    ax.set_xlabel('Task Latency')
    ax.set_ylabel('Frequency')
    ax.set_title('Task Latency Distribution Comparison')
    ax.legend()
    plt.savefig(f'{save_dir}/latency_distribution.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {save_dir}/latency_distribution.png")
    plt.close()
    
    # 3. Resource utilization comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(agent_names))
    width = 0.35
    
    cpu_utils = [r['mean_cpu_util'] for r in results]
    mem_utils = [r['mean_mem_util'] for r in results]
    
    ax.bar(x - width/2, cpu_utils, width, label='CPU', alpha=0.8)
    ax.bar(x + width/2, mem_utils, width, label='Memory', alpha=0.8)
    
    ax.set_ylabel('Utilization')
    ax.set_title('Resource Utilization Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(agent_names, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/resource_utilization.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {save_dir}/resource_utilization.png")
    plt.close()
    
    # 4. Reward distribution boxplot
    fig, ax = plt.subplots(figsize=(10, 6))
    reward_data = [r['all_rewards'] for r in results]
    box = ax.boxplot(reward_data, labels=agent_names, patch_artist=True)
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(box['boxes'])))
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
    
    ax.set_ylabel('Cumulative Reward')
    ax.set_title('Reward Distribution Comparison')
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/reward_distribution.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {save_dir}/reward_distribution.png")
    plt.close()


def plot_learning_curves(log_paths, save_dir='plots'):
    """Plot learning curves from training logs."""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for log_path, agent_name in log_paths:
        if os.path.exists(log_path):
            # Read monitor CSV
            df = pd.read_csv(log_path, skiprows=1)
            
            # Plot episode rewards
            axes[0].plot(df['r'].values, label=agent_name, alpha=0.7)
            
            # Plot rolling mean
            window = 50
            rolling_mean = df['r'].rolling(window=window).mean()
            axes[1].plot(rolling_mean, label=agent_name, linewidth=2)
    
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Episode Reward')
    axes[0].set_title('Training Progress')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Average Reward (50-episode window)')
    axes[1].set_title('Smoothed Training Progress')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/learning_curves.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {save_dir}/learning_curves.png")
    plt.close()


def main(config_path='experiments/config.yaml', n_episodes=100, seed=42):
    """Main evaluation function."""
    print("=" * 60)
    print("Cloud Resource Allocation - Agent Evaluation")
    print("=" * 60)
    
    # Set random seed
    set_random_seeds(seed)
    
    # Load configuration
    config = load_config(config_path)
    env_config = config.get('environment', {})
    
    # Create evaluation environment
    def make_env():
        env = CloudAllocEnv(
            total_cpu=env_config.get('total_cpu', 100.0),
            total_memory=env_config.get('total_memory', 100.0),
            max_queue_size=env_config.get('max_queue_size', 5),
            max_timesteps=env_config.get('max_timesteps', 100),
            task_arrival_prob=env_config.get('task_arrival_prob', 0.3),
            reward_weights=env_config.get('reward_weights', None)
        )
        return env
    
    # Collect results
    all_results = []
    
    # Evaluate DQN
    if os.path.exists('models/dqn/dqn_final.zip'):
        print("\n" + "=" * 60)
        env = make_env()
        dqn_model = DQN.load('models/dqn/dqn_final', env=env)
        dqn_results = evaluate_agent(dqn_model, env, n_episodes, "DQN")
        all_results.append(dqn_results)
        env.close()
    else:
        print("\nDQN model not found, skipping...")
    
    # Evaluate Baselines
    print("\n" + "=" * 60)
    env = make_env()
    first_fit = FirstFitAllocator(env)
    ff_results = evaluate_agent(first_fit, env, n_episodes, "First-Fit")
    all_results.append(ff_results)
    env.close()
    
    print("\n" + "=" * 60)
    env = make_env()
    greedy = GreedyAllocator(env)
    greedy_results = evaluate_agent(greedy, env, n_episodes, "Greedy")
    all_results.append(greedy_results)
    env.close()
    
    # Save results to CSV
    print("\n" + "=" * 60)
    print("Saving results...")
    results_df = pd.DataFrame([
        {
            'Agent': r['agent_name'],
            'Mean Reward': r['mean_reward'],
            'Std Reward': r['std_reward'],
            'Mean Latency': r['mean_latency'],
            'Mean Throughput': r['mean_throughput'],
            'CPU Utilization': r['mean_cpu_util'],
            'Memory Utilization': r['mean_mem_util'],
            'SLA Violations': r['mean_sla_violations'],
            'Dropped Tasks': r['mean_dropped_tasks']
        }
        for r in all_results
    ])
    
    os.makedirs('logs', exist_ok=True)
    results_df.to_csv('logs/evaluation_results.csv', index=False)
    print("Results saved to: logs/evaluation_results.csv")
    
    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(results_df.to_string(index=False))
    print("=" * 60)
    
    # Generate plots
    print("\nGenerating plots...")
    plot_metrics_comparison(all_results)
    
    # Plot learning curves
    learning_log_paths = [
        ('logs/dqn/train_monitor.csv', 'DQN')
    ]
    plot_learning_curves(learning_log_paths)
    
    print("\n" + "=" * 60)
    print("Evaluation completed!")
    print("Plots saved to: plots/")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate cloud allocation agents')
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of evaluation episodes (default: 100)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--config', type=str, default='experiments/config.yaml',
                       help='Path to config file')
    
    args = parser.parse_args()
    
    main(config_path=args.config, n_episodes=args.episodes, seed=args.seed)
