# Cloud Resource Allocation using Reinforcement Learning

This project tackles the problem of efficiently allocating cloud resources (CPU and memory) to incoming tasks using reinforcement learning. The system simulates a simplified cloud environment where tasks arrive with varying resource requirements, and a DQN agent learns to make smart allocation decisions.

## What's Inside

The project contains:
- A custom environment built with Gymnasium that simulates cloud task scheduling
- A trained DQN (Deep Q-Network) agent that learned resource allocation strategies
- Two baseline strategies (First-Fit and Greedy) for performance comparison
- Complete evaluation framework with metrics and visualizations

## Quick Start

### Option 1: Local Setup (Recommended for Development)

**Step 1: Setup Environment**
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On Linux/Mac
pip install -r requirements.txt
```

**Step 2: Test Environment**
```bash
python test_env.py
```

**Step 3: Train DQN Agent**
```bash
python agents\train_dqn.py
```

For quick testing (reduces training time):
```bash
python agents\train_dqn.py --timesteps 5000
```

**Step 4: Evaluate and Generate Plots**
```bash
python evaluate.py
```

Results will be saved in:
- `models/dqn/` - Trained model
- `logs/` - Training metrics
- `plots/` - Visualization images

### Option 2: Docker (Easiest - One Command!)

If you have Docker installed, run the entire project with:

```bash
docker-compose up
```

This automatically:
1. Builds the Docker image
2. Trains the DQN agent (100k timesteps)
3. Runs evaluation
4. Saves models, logs, and plots to your local folders

**Individual Docker Commands:**

Build the image (first time only):
```bash
docker build -t rl-cloud-allocation .
```

Train DQN:
```bash
docker run -v "%cd%\models:/app/models" -v "%cd%\logs:/app/logs" rl-cloud-allocation
```

Run evaluation:
```bash
docker run -v "%cd%\models:/app/models" -v "%cd%\logs:/app/logs" -v "%cd%\plots:/app/plots" rl-cloud-allocation python evaluate.py
```

**Note:** The `-v` flags ensure your results are saved to your local machine, not lost inside the container.

## Project Structure

```
├── envs/                    
│   └── cloud_alloc_env.py   # Gymnasium environment
├── agents/                   
│   ├── baselines.py         # First-Fit and Greedy strategies
│   └── train_dqn.py         # DQN training script
├── evaluate.py              # Evaluation and plotting
├── experiments/
│   └── config.yaml          # Configuration file
├── models/                  # Saved models
├── logs/                    # Training logs and metrics
├── plots/                   # Generated visualizations
├── Dockerfile               # Docker image definition
└── docker-compose.yml       # Multi-service orchestration
```

## How It Works

### Environment

The environment simulates a cloud system where:
- Tasks arrive randomly (30% probability each timestep)
- Each task needs CPU and memory resources
- Tasks have execution times and deadlines
- The agent decides how much resource to allocate (0%, 25%, 50%, 75%, or 100%)

### Agent

The DQN agent learns by:
- Observing the current system state (available resources, queued tasks)
- Choosing allocation actions
- Receiving rewards based on resource efficiency and task completion
- Updating its policy through experience replay

### Baselines

Two simple strategies for comparison:

**First-Fit**: Always allocates the minimum needed resources (25%)  
**Greedy**: Always tries to allocate maximum available resources

## Results

After training for 100,000 timesteps, the DQN agent typically achieves:
- Lower average task latency than both baselines
- Better balance between resource utilization and task waiting time
- Fewer SLA violations compared to simple heuristics

Check `logs/evaluation_results.csv` for detailed metrics.

## Configuration

Edit `experiments/config.yaml` to adjust:
```yaml
environment:
  total_cpu: 100.0
  total_memory: 100.0
  max_queue_size: 5
  task_arrival_prob: 0.3
  
dqn:
  learning_rate: 0.001
  buffer_size: 50000
  batch_size: 32
```

## Monitoring Training

View real-time training progress with TensorBoard:

```bash
tensorboard --logdir logs
```

Then open http://localhost:6006 in your browser.

## Requirements

- Python 3.9+
- Gymnasium 0.29.1
- Stable-Baselines3 2.2.1
- PyTorch 2.0.1
- Docker (optional, for containerized execution)

Full dependencies listed in `requirements.txt`

## Reproducibility

All experiments use fixed random seeds (seed=42) for reproducibility:
- Model checkpoints saved every 10,000 steps
- Episode length fixed at 100 timesteps
- Reward function balances latency, utilization, and SLA compliance

## Expected Training Time

- Quick test (5k timesteps): ~30 seconds
- Full training (100k timesteps): ~2 minutes
- Evaluation (100 episodes): ~10 seconds

## Troubleshooting

**Issue**: Import errors  
**Solution**: Make sure virtual environment is activated and dependencies installed

**Issue**: Docker containers exit immediately  
**Solution**: Use volume mounts (`-v`) to save outputs to local folders

**Issue**: Out of memory during training  
**Solution**: Reduce `buffer_size` in `config.yaml`

## License

This project was developed as part of a reinforcement learning assignment focusing on cloud resource optimization.
