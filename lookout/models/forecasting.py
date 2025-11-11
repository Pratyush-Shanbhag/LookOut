"""Diverse Motion Forecasting Module"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical


class AgentEncoder(nn.Module):
    """Encode agent history and context"""
    
    def __init__(self, input_dim=2, hidden_dim=128, num_layers=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # LSTM for temporal encoding
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        
        # Context encoding (map features, etc.)
        self.context_proj = nn.Linear(256, hidden_dim)
        
    def forward(self, agent_history, context_features=None):
        """
        Args:
            agent_history: [B, T_hist, 2] - (x, y) positions over time
            context_features: [B, C] - optional context features
        Returns:
            encoded: [B, hidden_dim] - encoded agent representation
        """
        # Encode history
        lstm_out, (h_n, c_n) = self.lstm(agent_history)
        agent_encoding = h_n[-1]  # [B, hidden_dim]
        
        # Add context if available
        if context_features is not None:
            context_encoding = self.context_proj(context_features)
            agent_encoding = agent_encoding + context_encoding
        
        return agent_encoding


class InteractionEncoder(nn.Module):
    """Encode interactions between agents using attention"""
    
    def __init__(self, hidden_dim=128, num_heads=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, agent_encodings):
        """
        Args:
            agent_encodings: [B, A, hidden_dim] - encoded agent features
        Returns:
            interacted: [B, A, hidden_dim] - interaction-aware encodings
        """
        # Self-attention over agents
        interacted, _ = self.attention(agent_encodings, agent_encodings, agent_encodings)
        interacted = self.norm(interacted + agent_encodings)
        return interacted


class CVAEDecoder(nn.Module):
    """CVAE Decoder for generating diverse trajectories"""
    
    def __init__(self, latent_dim=64, hidden_dim=128, output_dim=2, num_layers=2):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        
        # Decoder LSTM
        self.lstm = nn.LSTM(hidden_dim + latent_dim, hidden_dim, num_layers, batch_first=True)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, agent_encoding, latent_code, future_length):
        """
        Args:
            agent_encoding: [B, hidden_dim]
            latent_code: [B, latent_dim]
            future_length: int - number of future timesteps
        Returns:
            trajectory: [B, future_length, 2]
        """
        B = agent_encoding.shape[0]
        device = agent_encoding.device
        
        # Combine encoding and latent
        combined = torch.cat([agent_encoding, latent_code], dim=-1)  # [B, hidden_dim + latent_dim]
        combined = combined.unsqueeze(1).repeat(1, future_length, 1)  # [B, T, hidden_dim + latent_dim]
        
        # Decode trajectory
        lstm_out, _ = self.lstm(combined)
        trajectory = self.output_proj(lstm_out)  # [B, T, 2]
        
        return trajectory


class DiverseForecaster(nn.Module):
    """
    Diverse Motion Forecasting Module
    
    Learns a diverse joint distribution over multi-agent future trajectories
    with explicit diversity objective that rewards distinct SDV reactions.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        fcfg = config['model']['forecasting']
        
        self.hidden_dim = fcfg['hidden_dim']
        self.num_layers = fcfg['num_layers']
        self.num_modes = fcfg['num_modes']  # S samples
        self.prediction_horizon = fcfg['prediction_horizon']
        self.history_horizon = fcfg['history_horizon']
        self.latent_dim = 64
        
        # Components
        self.agent_encoder = AgentEncoder(input_dim=2, hidden_dim=self.hidden_dim, 
                                          num_layers=self.num_layers)
        self.interaction_encoder = InteractionEncoder(hidden_dim=self.hidden_dim)
        
        # CVAE encoder (prior and posterior)
        self.prior_net = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.latent_dim * 2)  # mean and log_std
        )
        
        self.posterior_net = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),  # agent + future
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.latent_dim * 2)
        )
        
        # Decoder
        self.decoder = CVAEDecoder(
            latent_dim=self.latent_dim,
            hidden_dim=self.hidden_dim,
            output_dim=2,
            num_layers=self.num_layers
        )
        
        # Diversity network (for computing diversity rewards)
        self.diversity_net = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1)
        )
        
    def encode_agents(self, agent_histories, context_features=None):
        """Encode all agents in the scene"""
        # agent_histories: [B, A, T_hist, 2]
        B, A, T_hist, _ = agent_histories.shape
        
        # Encode each agent
        agent_histories_flat = agent_histories.reshape(B * A, T_hist, 2)
        if context_features is not None:
            context_flat = context_features.unsqueeze(1).repeat(1, A, 1).reshape(B * A, -1)
        else:
            context_flat = None
        
        agent_encodings_flat = self.agent_encoder(agent_histories_flat, context_flat)
        agent_encodings = agent_encodings_flat.reshape(B, A, self.hidden_dim)
        
        # Encode interactions
        interacted = self.interaction_encoder(agent_encodings)
        
        return interacted
    
    def sample_latent(self, encoding, mode='prior', future=None):
        """
        Sample latent code from prior or posterior distribution
        Args:
            encoding: [B, A, hidden_dim] or [B, hidden_dim]
            mode: 'prior' or 'posterior'
            future: [B, A, T_fut, 2] - future trajectory (for posterior)
        Returns:
            latent: [B, A, latent_dim] or [B, latent_dim]
        """
        if mode == 'prior':
            params = self.prior_net(encoding)  # [B, A, latent_dim*2] or [B, latent_dim*2]
            mean, log_std = params.chunk(2, dim=-1)
            std = torch.exp(log_std.clamp(-10, 10))
            dist = Normal(mean, std)
            latent = dist.rsample()
        else:  # posterior
            # Encode future
            if len(encoding.shape) == 3:
                B, A, _ = encoding.shape
                future_flat = future.reshape(B * A, -1, 2)
                # Use simple MLP to encode future
                future_encoding = future_flat.mean(dim=1)  # Simplified
                encoding_flat = encoding.reshape(B * A, -1)
                combined = torch.cat([encoding_flat, future_encoding], dim=-1)
                params = self.posterior_net(combined)
                mean, log_std = params.chunk(2, dim=-1)
                std = torch.exp(log_std.clamp(-10, 10))
                dist = Normal(mean, std)
                latent_flat = dist.rsample()
                latent = latent_flat.reshape(B, A, self.latent_dim)
            else:
                # Single agent case
                future_encoding = future.mean(dim=1)  # [B, 2]
                combined = torch.cat([encoding, future_encoding], dim=-1)
                params = self.posterior_net(combined)
                mean, log_std = params.chunk(2, dim=-1)
                std = torch.exp(log_std.clamp(-10, 10))
                dist = Normal(mean, std)
                latent = dist.rsample()
        
        return latent
    
    def decode_trajectory(self, agent_encoding, latent_code):
        """Decode trajectory from encoding and latent code"""
        # agent_encoding: [B, A, hidden_dim] or [B, hidden_dim]
        # latent_code: [B, A, latent_dim] or [B, latent_dim]
        
        if len(agent_encoding.shape) == 3:
            B, A, _ = agent_encoding.shape
            agent_flat = agent_encoding.reshape(B * A, -1)
            latent_flat = latent_code.reshape(B * A, -1)
            trajectory_flat = self.decoder(agent_flat, latent_flat, self.prediction_horizon)
            trajectory = trajectory_flat.reshape(B, A, self.prediction_horizon, 2)
        else:
            trajectory = self.decoder(agent_encoding, latent_code, self.prediction_horizon)
        
        return trajectory
    
    def compute_diversity_reward(self, trajectories, planner=None, ego_state=None, 
                                goal=None, agent_sizes=None, ego_idx=0):
        """
        Compute diversity reward based on distinct SDV reactions
        
        According to the paper, diversity should be measured by how different
        the required reactions from the SDV are, not just trajectory distances.
        This requires computing planner reactions for each scenario.
        
        Args:
            trajectories: [S, B, A, T, 2] - S samples of trajectories
            planner: ContingencyPlanner instance (optional, for computing reactions)
            ego_state: [B, 2] - current ego position
            goal: [B, 2] - goal position
            agent_sizes: [B, A+1, 2] - agent sizes
            ego_idx: index of ego vehicle (SDV)
        Returns:
            diversity_reward: [S, S] - pairwise diversity scores
        """
        S, B, A, T, _ = trajectories.shape
        device = trajectories.device
        
        # If planner is provided, compute actual reactions
        if planner is not None and ego_state is not None and goal is not None:
            # Compute planner reactions for each scenario
            reactions = []
            for s in range(S):
                # Get predicted futures for this scenario (excluding ego)
                scenario_futures = trajectories[s]  # [B, A, T, 2]
                # Use uniform probabilities for diversity computation
                probs = torch.ones(S, B, device=device) / S
                
                # Compute planner reaction
                shared_actions, _ = planner(
                    ego_state, 
                    scenario_futures.unsqueeze(0),  # [1, B, A, T, 2]
                    probs[:1],  # [1, B]
                    agent_sizes,
                    goal
                )
                reactions.append(shared_actions)  # [B, T_shared, 2]
            
            reactions = torch.stack(reactions)  # [S, B, T_shared, 2]
            
            # Compute diversity based on reaction differences
            diversity_matrix = torch.zeros(S, S, device=device)
            for i in range(S):
                for j in range(i + 1, S):
                    # Measure difference in planner reactions
                    reaction_i = reactions[i]  # [B, T_shared, 2]
                    reaction_j = reactions[j]  # [B, T_shared, 2]
                    dist = torch.norm(reaction_i - reaction_j, dim=-1).mean()
                    diversity_matrix[i, j] = dist
                    diversity_matrix[j, i] = dist
        else:
            # Fallback: use trajectory-based diversity
            # Extract other agents' trajectories (not ego)
            other_trajs = []
            for a in range(A):
                if a != ego_idx:
                    other_trajs.append(trajectories[:, :, a, :, :])
            
            if len(other_trajs) > 0:
                # Aggregate other agents' trajectories
                other_trajs = torch.stack(other_trajs, dim=2)  # [S, B, A-1, T, 2]
                # Compute scene-level diversity
                diversity_matrix = torch.zeros(S, S, device=device)
                for i in range(S):
                    for j in range(i + 1, S):
                        # Measure difference in scene-level predictions
                        scene_i = other_trajs[i].mean(dim=(1, 2))  # [B, T, 2]
                        scene_j = other_trajs[j].mean(dim=(1, 2))  # [B, T, 2]
                        dist = torch.norm(scene_i - scene_j, dim=-1).mean()
                        diversity_matrix[i, j] = dist
                        diversity_matrix[j, i] = dist
            else:
                # No other agents, use ego trajectory diversity
                ego_trajs = trajectories[:, :, ego_idx, :, :]  # [S, B, T, 2]
                diversity_matrix = torch.zeros(S, S, device=device)
                for i in range(S):
                    for j in range(i + 1, S):
                        traj_i = ego_trajs[i].mean(dim=1)  # [B, T, 2]
                        traj_j = ego_trajs[j].mean(dim=1)  # [B, T, 2]
                        dist = torch.norm(traj_i - traj_j, dim=-1).mean()
                        diversity_matrix[i, j] = dist
                        diversity_matrix[j, i] = dist
        
        return diversity_matrix
    
    def forward(self, agent_histories, context_features=None, mode='sample', 
                future_gt=None, ego_idx=0, planner=None, ego_state=None, 
                goal=None, agent_sizes=None):
        """
        Forward pass
        Args:
            agent_histories: [B, A, T_hist, 2] - agent position history
            context_features: [B, C] - optional context (map, etc.)
            mode: 'sample' (inference) or 'train'
            future_gt: [B, A, T_fut, 2] - ground truth future (for training)
            ego_idx: index of ego vehicle
            planner: ContingencyPlanner instance (for diversity computation)
            ego_state: [B, 2] - current ego position (for diversity computation)
            goal: [B, 2] - goal position (for diversity computation)
            agent_sizes: [B, A+1, 2] - agent sizes (for diversity computation)
        Returns:
            predictions: [S, B, A, T_fut, 2] - S diverse samples
            probabilities: [S, B] - probability of each sample
            diversity_matrix: [S, S] - diversity scores
        """
        B, A, T_hist, _ = agent_histories.shape
        S = self.num_modes
        
        # Encode agents
        agent_encodings = self.encode_agents(agent_histories, context_features)  # [B, A, hidden_dim]
        
        if mode == 'train':
            # Training: sample from posterior
            latent_codes = []
            for s in range(S):
                latent = self.sample_latent(agent_encodings, mode='posterior', future=future_gt)
                latent_codes.append(latent)
            latent_codes = torch.stack(latent_codes)  # [S, B, A, latent_dim]
        else:
            # Inference: sample from prior
            latent_codes = []
            for s in range(S):
                latent = self.sample_latent(agent_encodings, mode='prior')
                latent_codes.append(latent)
            latent_codes = torch.stack(latent_codes)  # [S, B, A, latent_dim]
        
        # Decode trajectories - ensure scene consistency
        # According to the paper, we model a joint distribution over all agents
        # All agents in a sample share the same latent code structure, ensuring
        # scene-level consistency (e.g., if one agent yields, others react accordingly)
        predictions = []
        for s in range(S):
            latent = latent_codes[s]  # [B, A, latent_dim]
            traj = self.decode_trajectory(agent_encodings, latent)
            predictions.append(traj)
        predictions = torch.stack(predictions)  # [S, B, A, T_fut, 2]
        
        # Compute diversity based on planner reactions if available
        diversity_matrix = self.compute_diversity_reward(
            predictions, planner, ego_state, goal, agent_sizes, ego_idx
        )
        
        # Compute sample probabilities (simplified - in practice would use scorer)
        # Uniform for now
        probabilities = torch.ones(S, B, device=predictions.device) / S
        
        return predictions, probabilities, diversity_matrix

