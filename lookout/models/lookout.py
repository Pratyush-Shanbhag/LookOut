"""LookOut: End-to-end autonomy system"""

import torch
import torch.nn as nn

from .detection import VoxelDetector
from .forecasting import DiverseForecaster
from .scoring import ScenarioScorer
from .planning import ContingencyPlanner


class LookOut(nn.Module):
    """
    LookOut: Full end-to-end autonomy system
    
    Composed of:
    1. Detection: 3D object detection from LiDAR
    2. Forecasting: Diverse multi-agent trajectory prediction
    3. Scoring: Scenario probability estimation
    4. Planning: Contingency planning with shared actions
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Initialize modules
        self.detector = VoxelDetector(config)
        self.forecaster = DiverseForecaster(config)
        self.scorer = ScenarioScorer(config)
        self.planner = ContingencyPlanner(config)
        
    def forward(self, point_clouds, agent_histories, ego_state, goal, 
                context_features=None, ego_idx=0, mode='inference', **kwargs):
        """
        Forward pass through entire pipeline
        Args:
            point_clouds: List of point clouds [N, 4] (x, y, z, intensity)
            agent_histories: [B, A, T_hist, 2] - agent position history
            ego_state: [B, 2] - current ego position
            goal: [B, 2] - goal position
            context_features: [B, C] - optional context (map, etc.)
            ego_idx: index of ego vehicle in agent_histories
            mode: 'inference' or 'train'
        Returns:
            detections: List of detections
            predictions: [S, B, A, T, 2] - diverse trajectory predictions
            probabilities: [S, B] - scenario probabilities
            shared_action: [B, T_shared, 2] - shared short-term action
            contingent_plans: [B, S, T_plan, 2] - contingent long-term plans
        """
        # 1. Detection
        detections, detection_features = self.detector(point_clouds)
        
        # 2. Forecasting
        # Get agent sizes for diversity computation
        B = agent_histories.shape[0]
        A = agent_histories.shape[1]
        agent_sizes = torch.ones(B, A + 1, 2, device=agent_histories.device) * 2.0  # Default size
        
        # Get future_gt if available (for training)
        future_gt = None
        if mode == 'train' and 'agent_futures' in kwargs:
            future_gt = kwargs['agent_futures']
        
        forecaster_output = self.forecaster(
            agent_histories, context_features, mode=mode, ego_idx=ego_idx,
            planner=self.planner, ego_state=ego_state, goal=goal, agent_sizes=agent_sizes,
            future_gt=future_gt
        )
        
        # Unpack forecaster output (now includes prior/posterior params)
        if len(forecaster_output) == 7:
            predictions, uniform_probs, diversity_matrix, prior_means, prior_log_stds, posterior_means, posterior_log_stds = forecaster_output
        else:
            # Backward compatibility: old format without prior/posterior
            predictions, uniform_probs, diversity_matrix = forecaster_output
            prior_means = None
            prior_log_stds = None
            posterior_means = None
            posterior_log_stds = None
        
        # 3. Scoring
        # Skip scoring during training to save memory (only needed for inference)
        if mode == 'train':
            # Create dummy outputs for training
            num_modes = predictions.shape[0]
            B = predictions.shape[1]
            device = predictions.device
            scores = torch.zeros(num_modes, B, 1, device=device)
            probabilities = torch.ones(num_modes, B, device=device) / num_modes
        else:
            agent_encodings = self.forecaster.encode_agents(agent_histories, context_features)
            scores, probabilities = self.scorer(agent_encodings, predictions)
        
        # 4. Planning
        # Skip planning during training to save memory (only needed for inference)
        if mode == 'train':
            # Create dummy outputs for training
            B = ego_state.shape[0]
            device = ego_state.device
            shared_actions = torch.zeros(B, self.planner.shared_action_horizon, 2, device=device)
            contingent_plans = torch.zeros(B, predictions.shape[0], 
                                          self.planner.planning_horizon, 2, device=device)
        else:
            # Use agent sizes computed above
            shared_actions, contingent_plans = self.planner(
                ego_state, predictions, probabilities, agent_sizes, goal
            )
        
        return {
            'detections': detections,
            'predictions': predictions,
            'probabilities': probabilities,
            'shared_action': shared_actions,
            'contingent_plans': contingent_plans,
            'diversity_matrix': diversity_matrix,
            'prior_mean': prior_means,
            'prior_log_std': prior_log_stds,
            'posterior_mean': posterior_means,
            'posterior_log_std': posterior_log_stds
        }

