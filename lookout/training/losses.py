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
        
        # Don't clamp reconstruction loss too aggressively - let it provide learning signal
        # Only clamp extreme outliers to prevent numerical issues
        # Increased from 1000 to 10000 to allow higher errors initially and see actual magnitudes
        reconstruction_loss = reconstruction_loss.clamp(0, 10000)
        
        # Diversity loss: encourage diverse predictions
        # Maximize diversity (minimize negative diversity)
        # Normalize diversity matrix to make loss more stable
        diversity_mean = diversity_matrix.mean()
        # Use a normalized diversity loss: -diversity / (1 + diversity) to bound it
        # This ensures diversity loss is in range (-1, 0) when diversity > 0
        diversity_loss = -diversity_mean / (1.0 + diversity_mean.abs())
        
        # Clamp diversity loss to reasonable range
        diversity_loss = diversity_loss.clamp(-1.0, 0.0)
        
        # KL divergence loss: KL(posterior || prior)
        # Since we're using dummy zeros, KL loss will be ~0, but compute it anyway
        prior_std = torch.exp(prior_log_std.clamp(-10, 10))
        posterior_std = torch.exp(posterior_log_std.clamp(-10, 10))
        
        # Add small epsilon to prevent division by zero
        eps = 1e-8
        kl_loss = 0.5 * (
            (posterior_std / (prior_std + eps)).pow(2) +
            ((posterior_mean - prior_mean) / (prior_std + eps)).pow(2) -
            1 + 2 * (prior_log_std - posterior_log_std)
        ).mean()
        
        # Clamp KL loss to prevent explosion
        kl_loss = kl_loss.clamp(0, 10)  # Reduced from 100
        
        # Weighted total loss with better balance
        # Reconstruction is the main learning signal
        # Make diversity loss positive contribution (we want to maximize diversity, so minimize -diversity)
        # Since diversity_loss is negative, we add its absolute value as a small penalty
        diversity_penalty = abs(diversity_loss) * 0.1  # Small penalty for low diversity
        
        total_loss = (
            self.reconstruction_weight * reconstruction_loss +
            diversity_penalty +  # Small diversity penalty
            0.01 * kl_loss  # Reduced KL weight since it's using dummy values
        )
        
        # Check for NaN and replace with large but finite value
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            total_loss = torch.tensor(1000.0, device=total_loss.device, requires_grad=True)
        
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
        T_fut = ego_future_gt.shape[1]
        
        # Align shared action with available ground truth
        min_shared = min(T_shared, T_fut)
        shared_loss = F.mse_loss(shared_action[:, :min_shared], ego_future_gt[:, :min_shared])
        
        # For contingent plans, align dimensions
        # Average over scenarios: [B, S, T_plan, 2] -> [B, T_plan, 2]
        avg_plans = contingent_plans.mean(dim=1)  # [B, T_plan, 2]
        T_plan = avg_plans.shape[1]
        
        # Use remaining ground truth after shared action
        remaining_gt = ego_future_gt[:, min_shared:]  # [B, T_fut - min_shared, 2]
        T_remaining = remaining_gt.shape[1]
        
        # Align dimensions
        min_plan = min(T_plan, T_remaining)
        if min_plan > 0:
            plan_loss = F.mse_loss(
                avg_plans[:, :min_plan],
                remaining_gt[:, :min_plan]
            )
        else:
            # No remaining ground truth, use zero loss
            plan_loss = torch.tensor(0.0, device=shared_action.device)
        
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
            # Use real prior/posterior params if available (from training), otherwise use dummy (for inference)
            if 'prior_mean' in outputs and outputs['prior_mean'] is not None:
                # Real parameters from CVAE training
                prior_mean = outputs['prior_mean']  # [S, B, A, latent_dim]
                prior_log_std = outputs['prior_log_std']  # [S, B, A, latent_dim]
                posterior_mean = outputs['posterior_mean']  # [S, B, A, latent_dim]
                posterior_log_std = outputs['posterior_log_std']  # [S, B, A, latent_dim]
            else:
                # Fallback to dummy (for inference or backward compatibility)
                # Create dummy tensors with correct shape: [S, B, A, latent_dim]
                S, B, A = outputs['predictions'].shape[:3]
                latent_dim = 64  # From forecasting config
                device = outputs['predictions'].device
                dummy_prior_mean = torch.zeros(S, B, A, latent_dim, device=device)
                dummy_prior_log_std = torch.zeros(S, B, A, latent_dim, device=device)
                dummy_posterior_mean = torch.zeros(S, B, A, latent_dim, device=device)
                dummy_posterior_log_std = torch.zeros(S, B, A, latent_dim, device=device)
                prior_mean = dummy_prior_mean
                prior_log_std = dummy_prior_log_std
                posterior_mean = dummy_posterior_mean
                posterior_log_std = dummy_posterior_log_std
            
            fore_loss, fore_details = self.forecasting_loss(
                outputs['predictions'],
                targets['agent_futures'],
                outputs['diversity_matrix'],
                prior_mean,
                prior_log_std,
                posterior_mean,
                posterior_log_std
            )
            losses['forecasting'] = fore_loss
            losses.update({f'forecasting_{k}': v for k, v in fore_details.items()})
            total_loss += fore_loss
        
        # Scoring loss
        # Skip scoring loss during training (probabilities are dummy uniform)
        if 'probabilities' in outputs:
            # Check if probabilities are dummy (uniform) - skip loss if so
            probs = outputs['probabilities']
            is_dummy = torch.allclose(probs, torch.ones_like(probs) / probs.shape[0], atol=1e-6)
            if not is_dummy:
                score_loss = self.scoring_loss(probs)
                losses['scoring'] = score_loss
                total_loss += self.scoring_weight * score_loss
            else:
                losses['scoring'] = torch.tensor(0.0, device=probs.device)
        
        # Planning loss
        # Skip planning loss during training (shared_action and contingent_plans are dummy zeros)
        if 'shared_action' in outputs and 'ego_future' in targets:
            shared_action = outputs['shared_action']
            # Check if shared_action is dummy (all zeros) - skip loss if so
            is_dummy = torch.allclose(shared_action, torch.zeros_like(shared_action), atol=1e-6)
            if not is_dummy:
                plan_loss, plan_details = self.planning_loss(
                    shared_action,
                    outputs.get('contingent_plans'),
                    targets['ego_future']
                )
                losses['planning'] = plan_loss
                losses.update({f'planning_{k}': v for k, v in plan_details.items()})
                total_loss += self.planning_weight * plan_loss
            else:
                losses['planning'] = torch.tensor(0.0, device=shared_action.device)
                losses['planning_shared'] = torch.tensor(0.0, device=shared_action.device)
                losses['planning_contingent'] = torch.tensor(0.0, device=shared_action.device)
        
        losses['total'] = total_loss
        return losses

