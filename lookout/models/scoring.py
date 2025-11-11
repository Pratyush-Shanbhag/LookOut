"""Scenario Scoring Module for Probability Estimation"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScenarioScorer(nn.Module):
    """
    Estimates the probability of each future scenario
    Enables planner to account for unlikely but safety-critical scenarios
    without being overly conservative.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        scfg = config['model']['scoring']
        
        self.hidden_dim = scfg['hidden_dim']
        self.num_layers = scfg['num_layers']
        
        # Input: agent encodings + predicted trajectories
        # Encoding dimension: hidden_dim (from forecaster)
        # Trajectory: [S, A, T, 2] -> flattened
        # We'll compute input_dim dynamically in forward() based on actual T
        # For now, use a reasonable default (will be adjusted in forward)
        fcfg = config['model']['forecasting']
        prediction_horizon = fcfg.get('prediction_horizon', 50)
        input_dim = self.hidden_dim + 2 * prediction_horizon  # encoding + trajectory
        
        layers = []
        layers.append(nn.Linear(input_dim, self.hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(0.1))
        
        for _ in range(self.num_layers - 1):
            layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
        
        layers.append(nn.Linear(self.hidden_dim, 1))
        
        self.scorer = nn.Sequential(*layers)
        
    def forward(self, agent_encodings, predicted_trajectories):
        """
        Score each scenario
        Args:
            agent_encodings: [B, A, hidden_dim] - agent encodings from forecaster
            predicted_trajectories: [S, B, A, T, 2] - predicted trajectories
        Returns:
            scores: [S, B] - log probabilities for each scenario
            probabilities: [S, B] - normalized probabilities
        """
        S, B, A, T, _ = predicted_trajectories.shape
        
        # Flatten trajectories
        traj_flat = predicted_trajectories.reshape(S, B, A, -1)  # [S, B, A, T*2]
        
        # Combine with agent encodings
        # Expand encodings to match trajectories
        encodings_expanded = agent_encodings.unsqueeze(0).expand(S, -1, -1, -1)  # [S, B, A, hidden_dim]
        
        # Concatenate
        combined = torch.cat([encodings_expanded, traj_flat], dim=-1)  # [S, B, A, hidden_dim + T*2]
        
        # Check if input dimension matches scorer
        actual_input_dim = combined.shape[-1]
        expected_input_dim = self.scorer[0].in_features
        
        if actual_input_dim != expected_input_dim:
            # Dynamically create scorer if dimension mismatch
            # This handles variable prediction horizons
            layers = []
            layers.append(nn.Linear(actual_input_dim, self.hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            
            for _ in range(self.num_layers - 1):
                layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(0.1))
            
            layers.append(nn.Linear(self.hidden_dim, 1))
            self.scorer = nn.Sequential(*layers).to(combined.device)
        
        # Score each scenario
        scores = []
        for s in range(S):
            scenario_features = combined[s]  # [B, A, feature_dim]
            # Aggregate over agents (mean pooling)
            scenario_features = scenario_features.mean(dim=1)  # [B, feature_dim]
            score = self.scorer(scenario_features)  # [B, 1]
            scores.append(score.squeeze(-1))
        
        scores = torch.stack(scores)  # [S, B]
        
        # Normalize to probabilities
        probabilities = F.softmax(scores, dim=0)  # [S, B]
        
        return scores, probabilities

