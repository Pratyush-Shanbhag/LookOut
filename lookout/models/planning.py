"""Contingency Planner Module"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContingencyPlanner(nn.Module):
    """
    Contingency Planner
    
    Plans a short-term shared action that leads to different long-term
    contingent plans for each future scenario. Ensures safe reactions
    without being overly conservative.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        pcfg = config['model']['planning']
        
        self.planning_horizon = pcfg['planning_horizon']  # 10s at 10Hz
        self.shared_action_horizon = pcfg['shared_action_horizon']  # 1s at 10Hz
        self.num_contingent_plans = pcfg['num_contingent_plans']
        self.safety_margin = pcfg['safety_margin']
        self.comfort_weight = pcfg['comfort_weight']
        self.progress_weight = pcfg['progress_weight']
        
        # Trajectory parameterization (using polynomials or splines)
        # For simplicity, we'll use waypoint-based planning
        
    def compute_cost(self, trajectory, predicted_futures, probabilities, agent_sizes):
        """
        Compute cost for a trajectory given predicted futures
        Args:
            trajectory: [T, 2] - candidate trajectory
            predicted_futures: [S, A, T_fut, 2] - predicted futures for other agents
            probabilities: [S] - probability of each future
            agent_sizes: [A+1, 2] - sizes of agents (including ego)
        Returns:
            total_cost: scalar
        """
        S, A, T_fut, _ = predicted_futures.shape
        T_traj = trajectory.shape[0]
        device = trajectory.device
        
        # Safety cost: collision probability
        safety_cost = 0.0
        for s in range(S):
            prob = probabilities[s]
            for a in range(A):
                other_traj = predicted_futures[s, a]  # [T_fut, 2]
                # Align trajectory lengths - use minimum length
                min_len = min(T_traj, T_fut)
                traj_aligned = trajectory[:min_len]  # [min_len, 2]
                other_aligned = other_traj[:min_len]  # [min_len, 2]
                # Check for collisions
                distances = torch.norm(traj_aligned - other_aligned, dim=-1)  # [min_len]
                min_dist = (agent_sizes[0].sum() + agent_sizes[a+1].sum()) / 2.0
                collision_mask = distances < (min_dist + self.safety_margin)
                
                if collision_mask.any():
                    # High cost for collisions
                    safety_cost += prob * 1000.0
                else:
                    # Cost increases as distance decreases
                    safety_cost += prob * torch.exp(-distances.min() / 2.0)
        
        # Comfort cost: jerk and acceleration
        if len(trajectory) > 2:
            velocities = trajectory[1:] - trajectory[:-1]  # [T-1, 2]
            accelerations = velocities[1:] - velocities[:-1]  # [T-2, 2]
            jerk = accelerations[1:] - accelerations[:-1]  # [T-3, 2]
            
            comfort_cost = self.comfort_weight * (
                torch.norm(accelerations, dim=-1).mean() +
                torch.norm(jerk, dim=-1).mean()
            )
        else:
            comfort_cost = 0.0
        
        # Progress cost: distance traveled
        progress = torch.norm(trajectory[-1] - trajectory[0])
        progress_cost = -self.progress_weight * progress  # Negative because we want to maximize
        
        total_cost = safety_cost + comfort_cost + progress_cost
        return total_cost
    
    def optimize_trajectory(self, ego_state, predicted_futures, probabilities, agent_sizes, goal):
        """
        Optimize trajectory using gradient descent or optimization
        Args:
            ego_state: [2] - current (x, y) position
            predicted_futures: [S, A, T, 2]
            probabilities: [S]
            agent_sizes: [A+1, 2]
            goal: [2] - goal position
        Returns:
            shared_action: [shared_horizon, 2]
            contingent_plans: [S, planning_horizon, 2]
        """
        device = ego_state.device
        S, A, T, _ = predicted_futures.shape
        
        # Initialize shared action (straight line towards goal)
        shared_action = self._initialize_shared_action(ego_state, goal)
        
        # Optimize shared action
        shared_action = self._optimize_shared_action(
            shared_action, ego_state, predicted_futures, probabilities, agent_sizes
        )
        
        # For each scenario, plan contingent trajectory
        contingent_plans = []
        for s in range(S):
            # Start from end of shared action
            start_state = shared_action[-1]
            
            # Plan contingent trajectory
            contingent = self._plan_contingent(
                start_state, predicted_futures[s], agent_sizes, goal
            )
            contingent_plans.append(contingent)
        
        contingent_plans = torch.stack(contingent_plans)  # [S, planning_horizon, 2]
        
        return shared_action, contingent_plans
    
    def _initialize_shared_action(self, start, goal):
        """Initialize shared action as straight line"""
        device = start.device
        t = torch.linspace(0, 1, self.shared_action_horizon, device=device)
        trajectory = start.unsqueeze(0) + t.unsqueeze(1) * (goal - start).unsqueeze(0)
        return trajectory
    
    def _optimize_shared_action(self, init_action, ego_state, predicted_futures, 
                                probabilities, agent_sizes):
        """Optimize shared action to minimize expected cost"""
        # Simplified: use gradient descent on waypoints
        # Reduced iterations for memory efficiency
        action = init_action.clone()
        
        # Only require grad if we're in training mode
        if self.training:
            action = action.requires_grad_(True)
            optimizer = torch.optim.Adam([action], lr=0.1)
            
            # Reduce iterations during training to save memory
            num_iterations = 20  # Reduced from 50
            
            for _ in range(num_iterations):
                optimizer.zero_grad()
                
                # Compute cost for this action
                cost = self.compute_cost(action, predicted_futures, probabilities, agent_sizes)
                
                cost.backward()
                optimizer.step()
                
                # Clamp to reasonable bounds
                with torch.no_grad():
                    action.clamp_(-100, 100)
            
            return action.detach()
        else:
            # Inference: just return initialized action (or do simple optimization without gradients)
            return action
    
    def _plan_contingent(self, start_state, predicted_future, agent_sizes, goal):
        """Plan contingent trajectory for a specific future"""
        device = start_state.device
        T = self.planning_horizon - self.shared_action_horizon
        
        # Initialize as straight line to goal
        t = torch.linspace(0, 1, T, device=device)
        trajectory = start_state.unsqueeze(0) + t.unsqueeze(1) * (goal - start_state).unsqueeze(0)
        
        # Optimize to avoid collisions with predicted future
        # Only optimize if in training mode
        if self.training:
            # Reduced iterations for memory efficiency
            trajectory = trajectory.requires_grad_(True)
            optimizer = torch.optim.Adam([trajectory], lr=0.1)
            
            num_iterations = 15  # Reduced from 30
            for _ in range(num_iterations):
                optimizer.zero_grad()
                
                # Check collisions with all agents
                A = predicted_future.shape[0]
                T_fut = predicted_future.shape[1]
                T_traj = trajectory.shape[0]
                cost = 0.0
                for a in range(A):
                    other_traj = predicted_future[a]  # [T_fut, 2]
                    # Align trajectory lengths
                    min_len = min(T_traj, T_fut)
                    traj_aligned = trajectory[:min_len]  # [min_len, 2]
                    other_aligned = other_traj[:min_len]  # [min_len, 2]
                    distances = torch.norm(traj_aligned - other_aligned, dim=-1)  # [min_len]
                    min_dist = (agent_sizes[0].sum() + agent_sizes[a+1].sum()) / 2.0
                    collision_cost = torch.exp(-distances / 2.0).sum()
                    cost += collision_cost
                
                cost.backward()
                optimizer.step()
                
                # Clear intermediate tensors
                del cost
            
            return trajectory.detach()
        else:
            # Inference: return initialized trajectory
            return trajectory
    
    def forward(self, ego_state, predicted_futures, probabilities, agent_sizes, goal):
        """
        Forward pass
        Args:
            ego_state: [B, 2] - current ego position
            predicted_futures: [S, B, A, T, 2] - predicted futures
            probabilities: [S, B] - scenario probabilities
            agent_sizes: [B, A+1, 2] - agent sizes
            goal: [B, 2] - goal position
        Returns:
            shared_actions: [B, shared_horizon, 2]
            contingent_plans: [B, S, planning_horizon, 2]
        """
        B = ego_state.shape[0]
        device = ego_state.device
        
        shared_actions = []
        all_contingent_plans = []
        
        for b in range(B):
            shared, contingent = self.optimize_trajectory(
                ego_state[b],
                predicted_futures[:, b],
                probabilities[:, b],
                agent_sizes[b],
                goal[b]
            )
            shared_actions.append(shared)
            all_contingent_plans.append(contingent)
        
        shared_actions = torch.stack(shared_actions)  # [B, shared_horizon, 2]
        all_contingent_plans = torch.stack(all_contingent_plans)  # [B, S, planning_horizon, 2]
        
        return shared_actions, all_contingent_plans

