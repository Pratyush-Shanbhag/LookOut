"""Evaluation utilities for LookOut"""

import torch
from tqdm import tqdm
import numpy as np

from ..utils.metrics import (
    compute_map, compute_sade, compute_sasd, 
    compute_collision_rate
)


class Evaluator:
    """Evaluator for LookOut model"""
    
    def __init__(self, config, model, dataloader, device):
        self.config = config
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.model.eval()
        self.model.to(device)
    
    def evaluate(self):
        """Run evaluation"""
        all_metrics = {
            'mAP_vehicles': [],
            'mAP_pedestrians': [],
            'mAP_bicyclists': [],
            'minSADE': [],
            'meanSADE': [],
            'minSASD': [],
            'meanSASD': [],
            'collision_rate': [],
            'progress': [],
            'jerk': [],
            'acceleration': []
        }
        
        with torch.no_grad():
            for batch in tqdm(self.dataloader, desc='Evaluating'):
                # Move to device
                batch = self._to_device(batch)
                
                # Forward pass
                outputs = self.model(
                    batch['point_clouds'],
                    batch['agent_histories'],
                    batch['ego_states'],
                    batch['goals'],
                    context_features=batch.get('context_features'),
                    mode='inference'
                )
                
                # Compute metrics
                metrics = self._compute_metrics(outputs, batch)
                
                # Aggregate
                for k, v in metrics.items():
                    if k in all_metrics:
                        all_metrics[k].append(v)
        
        # Average metrics
        avg_metrics = {}
        for k, v in all_metrics.items():
            if len(v) > 0:
                avg_metrics[k] = np.mean(v)
            else:
                avg_metrics[k] = 0.0
        
        return avg_metrics
    
    def _compute_metrics(self, outputs, batch):
        """Compute metrics for a batch"""
        metrics = {}
        
        # Detection metrics (simplified)
        # In practice, would match detections to ground truth
        metrics['mAP_vehicles'] = 0.0
        metrics['mAP_pedestrians'] = 0.0
        metrics['mAP_bicyclists'] = 0.0
        
        # Forecasting metrics
        predictions = outputs['predictions']  # [S, B, A, T, 2]
        ground_truth = batch['agent_futures']  # [B, A, T, 2]
        
        # SADE (Scene Average Displacement Error)
        min_sade, mean_sade = compute_sade(predictions, ground_truth)
        metrics['minSADE'] = min_sade.item() if isinstance(min_sade, torch.Tensor) else min_sade
        metrics['meanSADE'] = mean_sade.item() if isinstance(mean_sade, torch.Tensor) else mean_sade
        
        # SASD (Scene Average Scale Displacement - diversity metric)
        min_sasd, mean_sasd = compute_sasd(predictions, ground_truth)
        metrics['minSASD'] = min_sasd.item() if isinstance(min_sasd, torch.Tensor) else min_sasd
        metrics['meanSASD'] = mean_sasd.item() if isinstance(mean_sasd, torch.Tensor) else mean_sasd
        
        # Planning metrics
        if 'shared_action' in outputs:
            shared_action = outputs['shared_action']  # [B, T_shared, 2]
            
            # Progress: distance traveled
            progress = torch.norm(shared_action[:, -1] - shared_action[:, 0], dim=-1).mean()
            metrics['progress'] = progress.item()
            
            # Jerk and acceleration
            if shared_action.shape[1] > 2:
                velocities = shared_action[:, 1:] - shared_action[:, :-1]
                accelerations = velocities[:, 1:] - velocities[:, :-1]
                
                jerk = accelerations[:, 1:] - accelerations[:, :-1]
                metrics['jerk'] = torch.norm(jerk, dim=-1).mean().item()
                metrics['acceleration'] = torch.norm(accelerations, dim=-1).mean().item()
            else:
                metrics['jerk'] = 0.0
                metrics['acceleration'] = 0.0
            
            # Collision rate
            if 'contingent_plans' in outputs:
                collision_rate = compute_collision_rate(
                    shared_action[0],
                    outputs['contingent_plans'][0],
                    batch['agent_sizes'][0]
                )
                metrics['collision_rate'] = collision_rate
            else:
                metrics['collision_rate'] = 0.0
        
        return metrics
    
    def _to_device(self, batch):
        """Move batch to device"""
        device_batch = {}
        for k, v in batch.items():
            if k == 'point_clouds':
                device_batch[k] = [pc.to(self.device) for pc in v]
            elif isinstance(v, torch.Tensor):
                device_batch[k] = v.to(self.device)
            else:
                device_batch[k] = v
        return device_batch

