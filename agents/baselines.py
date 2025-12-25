

import numpy as np
from typing import Optional


class BaselineAllocator:
    
    
    def __init__(self, env):
        self.env = env
        
    def predict(self, observation, deterministic=True):
        
        raise NotImplementedError


class FirstFitAllocator(BaselineAllocator):
    
    
    def predict(self, observation, deterministic=True):
        """Predict action using first-fit strategy."""
        # Extract queue length from observation
        queue_length_normalized = observation[2]
        queue_length = int(queue_length_normalized * self.env.max_queue_size)
        
        if queue_length == 0:
            # No tasks, skip
            return np.array([0]), None
        
        # Get available resources
        available_cpu_pct = observation[0]
        available_mem_pct = observation[1]
        
        # Get first task requirements (indices 4-7)
        task_cpu_req = observation[4] * 100  # Denormalize
        task_mem_req = observation[5] * 100
        
        # Check if we can allocate minimum resources (25%)
        if (task_cpu_req * 0.25 <= available_cpu_pct * 100 and
            task_mem_req * 0.25 <= available_mem_pct * 100):
            return np.array([1]), None  # Allocate 25%
        else:
            return np.array([0]), None  # Wait


class GreedyAllocator(BaselineAllocator):
    
    
    def predict(self, observation, deterministic=True):
        
        # Extract queue length from observation
        queue_length_normalized = observation[2]
        queue_length = int(queue_length_normalized * self.env.max_queue_size)
        
        if queue_length == 0:
            # No tasks, skip
            return np.array([0]), None
        
        # Get available resources
        available_cpu_pct = observation[0]
        available_mem_pct = observation[1]
        
        # Get first task requirements
        task_cpu_req = observation[4] * 100
        task_mem_req = observation[5] * 100
        
        # Try to allocate as much as possible
        if (task_cpu_req <= available_cpu_pct * 100 and
            task_mem_req <= available_mem_pct * 100):
            # Full allocation possible
            return np.array([4]), None
        elif (task_cpu_req * 0.75 <= available_cpu_pct * 100 and
              task_mem_req * 0.75 <= available_mem_pct * 100):
            return np.array([3]), None
        elif (task_cpu_req * 0.5 <= available_cpu_pct * 100 and
              task_mem_req * 0.5 <= available_mem_pct * 100):
            return np.array([2]), None
        elif (task_cpu_req * 0.25 <= available_cpu_pct * 100 and
              task_mem_req * 0.25 <= available_mem_pct * 100):
            return np.array([1]), None
        else:
            return np.array([0]), None  # Wait
