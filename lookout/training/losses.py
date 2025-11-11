"""Loss functions for LookOut training"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LookOutLoss(nn.Module):
    """
    Combined loss function for LookOut system
    
    Components:
    1. Detection loss (classification + regression)
    2. Forecasting loss (reconstruction + diversity + KL divergence)
    3. Scoring loss (probability estimation)
    4. Planning loss (safety + comfort + progress)
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Loss weights
        self.detection_weight = 1.0
        self.reconstruction_weight = config['model']['forecasting']['reconstruction_weight']
        self.diversity_weight = config['model']['forecasting']['diversity_weight']
        self.scoring_weight = 1.0
        self.planning_weight = 1.0
        
        # Detection losses
        self.cls_loss = nn.CrossEntropyLoss()
        self.reg_loss = nn.SmoothL1Loss()
        
    def detection_loss(self, detections, ground_truth):
        """Compute detection loss"""
        # Simplified - in practice would use proper matching and focal loss
        if len(detections) == 0 or len(ground_truth) == 0:
            return torch.tensor(0.0, device=detections[0].device if len(detections) > 0 else 'cpu')
        
        # For now, return dummy loss
        # Full implementation would match detections to ground truth
        return torch.tensor(0.0, device=detections[0].device)
    
    def forecasting_loss(self, predictions, ground_truth, diversity_matrix, 
                        prior_mean, prior_log_std, posterior_mean, posterior_log_std):
        """
        Compute forecasting loss
        Args:
            predictions: [S, B, A, T, 2]
            ground_truth: [B, A, T, 2]
            diversity_matrix: [S, S]
            prior_mean, prior_log_std: [S, B, A, latent_dim]
            posterior_mean, posterior_log_std: [S, B, A, latent_dim]
        """
        S, B, A, T, _ = predictions.shape
        
        # Reconstruction loss: min over samples
        errors = torch.norm(predictions - ground_truth.unsqueeze(0), dim=-1)  # [S, B, A, T]
        min_errors = errors.min(dim=0)[0]  # [B, A, T]
        reconstruction_loss = min_errors.mean()
        
        # Diversity loss: encourage diverse predictions
        # Maximize diversity (minimize negative diversity)
        diversity_loss = -diversity_matrix.mean()
        
        # KL divergence loss: KL(posterior || prior)
        prior_std = torch.exp(prior_log_std.clamp(-10, 10))
        posterior_std = torch.exp(posterior_log_std.clamp(-10, 10))
        
        kl_loss = 0.5 * (
            (posterior_std / prior_std).pow(2) +
            ((posterior_mean - prior_mean) / prior_std).pow(2) -
            1 + 2 * (prior_log_std - posterior_log_std)
        ).mean()
        
        total_loss = (
            self.reconstruction_weight * reconstruction_loss +
            self.diversity_weight * diversity_loss +
            0.1 * kl_loss  # KL weight
        )
        
        return total_loss, {
            'reconstruction': reconstruction_loss,
            'diversity': diversity_loss,
            'kl': kl_loss
        }
    
    def scoring_loss(self, probabilities, true_labels=None):
        """
        Compute scoring loss
        If true labels available, use cross-entropy
        Otherwise, encourage calibration
        """
        if true_labels is not None:
            # Cross-entropy loss
            loss = F.cross_entropy(probabilities, true_labels)
        else:
            # Encourage well-calibrated probabilities
            # Entropy regularization to avoid overconfident predictions
            entropy = -(probabilities * torch.log(probabilities + 1e-8)).sum(dim=0).mean()
            loss = -entropy  # Maximize entropy (uniform prior)
        
        return loss
    
    def planning_loss(self, shared_action, contingent_plans, ego_future_gt):
        """
        Compute planning loss
        Args:
            shared_action: [B, T_shared, 2]
            contingent_plans: [B, S, T_plan, 2]
            ego_future_gt: [B, T_fut, 2]
        """
        # L2 loss between shared action and first part of ground truth
        T_shared = shared_action.shape[1]
        shared_loss = F.mse_loss(shared_action, ego_future_gt[:, :T_shared])
        
        # For contingent plans, use min distance (best match)
        # This is simplified - in practice would use actual planner execution
        plan_loss = F.mse_loss(
            contingent_plans.mean(dim=1),  # Average over scenarios
            ego_future_gt[:, T_shared:]
        )
        
        total_loss = shared_loss + plan_loss
        return total_loss, {'shared': shared_loss, 'contingent': plan_loss}
    
    def forward(self, outputs, targets):
        """
        Compute total loss
        Args:
            outputs: dict from model forward pass
            targets: dict with ground truth data
        """
        losses = {}
        total_loss = 0.0
        
        # Detection loss
        det_loss = self.detection_loss(outputs['detections'], targets.get('detections_gt', []))
        losses['detection'] = det_loss
        total_loss += self.detection_weight * det_loss
        
        # Forecasting loss
        if 'predictions' in outputs and 'agent_futures' in targets:
            # Simplified - in practice would have prior/posterior params
            dummy_prior_mean = torch.zeros_like(outputs['predictions'][:, :, :, 0, 0])
            dummy_prior_log_std = torch.zeros_like(dummy_prior_mean)
            dummy_posterior_mean = dummy_prior_mean.clone()
            dummy_posterior_log_std = dummy_prior_log_std.clone()
            
            fore_loss, fore_details = self.forecasting_loss(
                outputs['predictions'],
                targets['agent_futures'],
                outputs['diversity_matrix'],
                dummy_prior_mean,
                dummy_prior_log_std,
                dummy_posterior_mean,
                dummy_posterior_log_std
            )
            losses['forecasting'] = fore_loss
            losses.update({f'forecasting_{k}': v for k, v in fore_details.items()})
            total_loss += fore_loss
        
        # Scoring loss
        if 'probabilities' in outputs:
            score_loss = self.scoring_loss(outputs['probabilities'])
            losses['scoring'] = score_loss
            total_loss += self.scoring_weight * score_loss
        
        # Planning loss
        if 'shared_action' in outputs and 'ego_future' in targets:
            plan_loss, plan_details = self.planning_loss(
                outputs['shared_action'],
                outputs['contingent_plans'],
                targets['ego_future']
            )
            losses['planning'] = plan_loss
            losses.update({f'planning_{k}': v for k, v in plan_details.items()})
            total_loss += self.planning_weight * plan_loss
        
        losses['total'] = total_loss
        return losses

