
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import List, Dict, Tuple, Optional
import random


class Task:
    
    
    def __init__(self, task_id: int, arrival_time: int, 
                 cpu_req: float, mem_req: float, 
                 base_runtime: int, deadline: int):
        self.task_id = task_id
        self.arrival_time = arrival_time
        self.cpu_req = cpu_req  # Percentage of total CPU
        self.mem_req = mem_req  # Percentage of total memory
        self.base_runtime = base_runtime
        self.deadline = deadline
        self.start_time = None
        self.allocated_cpu = 0.0
        self.allocated_mem = 0.0
        self.remaining_runtime = base_runtime
        
    def __repr__(self):
        return (f"Task(id={self.task_id}, cpu={self.cpu_req:.1f}%, "
                f"mem={self.mem_req:.1f}%, runtime={self.base_runtime})")


class CloudAllocEnv(gym.Env):
    
    
    metadata = {'render.modes': ['human']}
    
    def __init__(self, 
                 total_cpu: float = 100.0,
                 total_memory: float = 100.0,
                 max_queue_size: int = 5,
                 max_timesteps: int = 100,
                 task_arrival_prob: float = 0.3,
                 reward_weights: Optional[Dict[str, float]] = None):
        
        super(CloudAllocEnv, self).__init__()
        
        self.total_cpu = total_cpu
        self.total_memory = total_memory
        self.max_queue_size = max_queue_size
        self.max_timesteps = max_timesteps
        self.task_arrival_prob = task_arrival_prob
        
        # Reward function weights
        if reward_weights is None:
            reward_weights = {
                'latency': 0.5,
                'utilization': 0.3,
                'sla': 1.0,
                'completion': 0.1
            }
        self.reward_weights = reward_weights
        
        # Action space: 5 discrete actions
        # 0: Skip/wait, 1: 25% alloc, 2: 50% alloc, 3: 75% alloc, 4: 100% alloc
        self.action_space = spaces.Discrete(5)
        
        # Observation space: fixed-size vector
        # [available_cpu, available_mem, queue_length, timestep,
        #  task1_cpu, task1_mem, task1_runtime, task1_deadline,
        #  task2_cpu, task2_mem, task2_runtime, task2_deadline,
        #  ...]
        obs_size = 4 + (max_queue_size * 4)  # 4 + 5*4 = 24
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_size,), dtype=np.float32
        )
        
        # State variables
        self.current_step = 0
        self.available_cpu = total_cpu
        self.available_memory = total_memory
        self.task_queue: List[Task] = []
        self.running_tasks: List[Task] = []
        self.completed_tasks: List[Task] = []
        self.dropped_tasks: List[Task] = []
        self.task_counter = 0
        
        # Metrics
        self.total_latency = 0.0
        self.sla_violations = 0
        
    def reset(self, seed=None, options=None):
        """Reset the environment to initial state."""
        # Call parent reset for proper seed handling
        super().reset(seed=seed)
        
        # Set random seed if provided
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        self.current_step = 0
        self.available_cpu = self.total_cpu
        self.available_memory = self.total_memory
        self.task_queue = []
        self.running_tasks = []
        self.completed_tasks = []
        self.dropped_tasks = []
        self.task_counter = 0
        self.total_latency = 0.0
        self.sla_violations = 0
        
        # Generate initial tasks
        self._generate_new_tasks()
        
        return self._get_observation(), {}
    
    def step(self, action: int):
        
        # Process action
        reward = self._process_action(action)
        
        # Update running tasks
        self._update_running_tasks()
        
        # Generate new tasks
        self._generate_new_tasks()
        
        # Check for dropped tasks (queue overflow)
        self._check_queue_overflow()
        
        # Increment timestep
        self.current_step += 1
        
        # Check if episode is done (terminated vs truncated)
        terminated = False  # Episode doesn't end early
        truncated = self.current_step >= self.max_timesteps  # Time limit reached
        
        # Get observation
        obs = self._get_observation()
        
        # Prepare info dict
        info = {
            'completed_tasks': len(self.completed_tasks),
            'dropped_tasks': len(self.dropped_tasks),
            'sla_violations': self.sla_violations,
            'avg_latency': (self.total_latency / len(self.completed_tasks) 
                           if len(self.completed_tasks) > 0 else 0),
            'cpu_utilization': (self.total_cpu - self.available_cpu) / self.total_cpu,
            'mem_utilization': (self.total_memory - self.available_memory) / self.total_memory,
            'queue_length': len(self.task_queue)
        }
        
        return obs, reward, terminated, truncated, info
    
    def _process_action(self, action: int) -> float:
        """Process the agent's action and return reward."""
        reward = 0.0
        
        if action == 0 or len(self.task_queue) == 0:
            # Skip action or no tasks to process
            # Penalty for unused resources
            unused_cpu = self.available_cpu / self.total_cpu
            unused_mem = self.available_memory / self.total_memory
            reward -= self.reward_weights['utilization'] * (unused_cpu + unused_mem) / 2
            return reward
        
        # Get allocation percentage based on action
        alloc_percentages = {1: 0.25, 2: 0.50, 3: 0.75, 4: 1.0}
        alloc_pct = alloc_percentages[action]
        
        # Get first task in queue
        task = self.task_queue[0]
        
        # Calculate required resources
        required_cpu = task.cpu_req
        required_mem = task.mem_req
        
        # Calculate allocated resources
        allocated_cpu = required_cpu * alloc_pct
        allocated_mem = required_mem * alloc_pct
        
        # Check if resources are available
        if allocated_cpu <= self.available_cpu and allocated_mem <= self.available_memory:
            # Allocate resources
            task.allocated_cpu = allocated_cpu
            task.allocated_mem = allocated_mem
            task.start_time = self.current_step
            
            # Adjust runtime based on allocation percentage
            # Less allocation = longer runtime
            if alloc_pct < 1.0:
                task.remaining_runtime = int(task.base_runtime / alloc_pct)
            else:
                task.remaining_runtime = task.base_runtime
            
            # Update available resources
            self.available_cpu -= allocated_cpu
            self.available_memory -= allocated_mem
            
            # Move task to running
            self.task_queue.pop(0)
            self.running_tasks.append(task)
            
            # Small reward for task allocation
            reward += self.reward_weights['completion']
        else:
            # Cannot allocate - penalty for failed allocation attempt
            reward -= 0.05
        
        return reward
    
    def _update_running_tasks(self):
        """Update running tasks and free resources when completed."""
        completed_indices = []
        
        for i, task in enumerate(self.running_tasks):
            task.remaining_runtime -= 1
            
            if task.remaining_runtime <= 0:
                # Task completed
                completed_indices.append(i)
                
                # Free resources
                self.available_cpu += task.allocated_cpu
                self.available_memory += task.allocated_mem
                
                # Calculate latency (wait time + execution time)
                wait_time = task.start_time - task.arrival_time
                execution_time = self.current_step - task.start_time
                latency = wait_time + execution_time
                self.total_latency += latency
                
                # Check SLA violation
                if self.current_step > (task.arrival_time + task.deadline):
                    self.sla_violations += 1
                
                self.completed_tasks.append(task)
        
        # Remove completed tasks
        for i in sorted(completed_indices, reverse=True):
            self.running_tasks.pop(i)
    
    def _generate_new_tasks(self):
        """Generate new tasks with stochastic arrival."""
        if random.random() < self.task_arrival_prob:
            # Random task parameters
            cpu_req = random.uniform(10, 80)  # 10-80% CPU
            mem_req = random.uniform(10, 60)  # 10-60% memory
            base_runtime = random.randint(1, 10)  # 1-10 timesteps
            deadline = random.randint(5, 20)  # 5-20 timesteps from now
            
            task = Task(
                task_id=self.task_counter,
                arrival_time=self.current_step,
                cpu_req=cpu_req,
                mem_req=mem_req,
                base_runtime=base_runtime,
                deadline=deadline
            )
            
            self.task_counter += 1
            
            # Add to queue if not full
            if len(self.task_queue) < self.max_queue_size:
                self.task_queue.append(task)
    
    def _check_queue_overflow(self):
        """Drop tasks if queue overflows."""
        while len(self.task_queue) > self.max_queue_size:
            dropped_task = self.task_queue.pop(-1)
            self.dropped_tasks.append(dropped_task)
            # Penalty for dropping task
            # (will be reflected in metrics)
    
    def _get_observation(self) -> np.ndarray:
        
        obs = []
        
        # System state (4 values)
        obs.append(self.available_cpu / self.total_cpu)
        obs.append(self.available_memory / self.total_memory)
        obs.append(len(self.task_queue) / self.max_queue_size)
        obs.append(self.current_step / self.max_timesteps)
        
        # Task queue (up to max_queue_size tasks, 4 values each)
        for i in range(self.max_queue_size):
            if i < len(self.task_queue):
                task = self.task_queue[i]
                obs.append(task.cpu_req / 100.0)
                obs.append(task.mem_req / 100.0)
                obs.append(task.base_runtime / 10.0)  # Normalize by max runtime
                obs.append((task.deadline - (self.current_step - task.arrival_time)) / 20.0)
            else:
                # Padding for empty queue slots
                obs.extend([0.0, 0.0, 0.0, 0.0])
        
        return np.array(obs, dtype=np.float32)
    
    def render(self, mode='human'):
        
        if mode == 'human':
            print(f"\n=== Timestep {self.current_step} ===")
            print(f"Available CPU: {self.available_cpu:.1f}/{self.total_cpu}")
            print(f"Available Memory: {self.available_memory:.1f}/{self.total_memory}")
            print(f"Queue: {len(self.task_queue)} tasks")
            print(f"Running: {len(self.running_tasks)} tasks")
            print(f"Completed: {len(self.completed_tasks)} tasks")
            print(f"Dropped: {len(self.dropped_tasks)} tasks")
            print(f"SLA Violations: {self.sla_violations}")
    
    def close(self):
        
        pass
