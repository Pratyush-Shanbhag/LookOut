"""Comprehensive testing script for LookOut model

This script provides detailed evaluation of the trained LookOut model,
including metrics for detection, forecasting, scoring, and planning.
"""

import argparse
import torch
import json
import numpy as np
from pathlib import Path
import sys
from tqdm import tqdm
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from lookout.models import LookOut
from lookout.data import create_dataloader
from lookout.utils.config import load_config
from lookout.utils.metrics import compute_sade, compute_sasd, compute_collision_rate


def load_model(checkpoint_path, config, device):
    """Load model from checkpoint"""
    model = LookOut(config)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load state dict with strict=False to handle dynamic scorer dimensions
    # The scorer network is dynamically recreated based on input dimensions,
    # so we skip it during loading
    state_dict = checkpoint['model_state_dict']
    
    # Remove scorer weights since they may have different dimensions
    filtered_state_dict = {k: v for k, v in state_dict.items() 
                          if not k.startswith('scorer.scorer')}
    
    missing_keys, unexpected_keys = model.load_state_dict(filtered_state_dict, strict=False)
    if missing_keys:
        print(f"Warning: Missing keys (will use random init): {missing_keys[:5]}...")
    if unexpected_keys:
        print(f"Warning: Unexpected keys: {unexpected_keys[:5]}...")
    
    model.to(device)
    model.eval()
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    print(f"Best validation loss: {checkpoint.get('best_val_loss', 'unknown'):.4f}")
    return model


def compute_detection_metrics(detections, agent_sizes, num_agents):
    """Compute detection metrics (simplified)"""
    # In practice, would match detections to ground truth annotations
    metrics = {
        'num_detections': len(detections) if detections else 0,
        'num_ground_truth': num_agents,
        'detection_rate': len(detections) / max(num_agents, 1) if detections else 0.0
    }
    return metrics


def compute_forecasting_metrics(predictions, ground_truth, probabilities):
    """Compute comprehensive forecasting metrics"""
    # predictions: [S, B, A, T, 2]
    # ground_truth: [B, A, T, 2]
    # probabilities: [S, B]
    
    metrics = {}
    
    # SADE (Scene Average Displacement Error)
    min_sade, mean_sade = compute_sade(predictions, ground_truth)
    metrics['minSADE'] = min_sade.item() if isinstance(min_sade, torch.Tensor) else min_sade
    metrics['meanSADE'] = mean_sade.item() if isinstance(mean_sade, torch.Tensor) else mean_sade
    
    # SASD (Scene Average Scale Displacement - diversity)
    min_sasd, mean_sasd = compute_sasd(predictions, ground_truth)
    metrics['minSASD'] = min_sasd.item() if isinstance(min_sasd, torch.Tensor) else min_sasd
    metrics['meanSASD'] = mean_sasd.item() if isinstance(mean_sasd, torch.Tensor) else mean_sasd
    
    # Final Displacement Error (FDE) - error at final timestep
    S, B, A, T, _ = predictions.shape
    final_pred = predictions[:, :, :, -1, :]  # [S, B, A, 2]
    final_gt = ground_truth[:, :, -1, :]  # [B, A, 2]
    final_errors = torch.norm(final_pred - final_gt.unsqueeze(0), dim=-1)  # [S, B, A]
    min_fde = final_errors.min(dim=0)[0].mean()  # [B, A] -> scalar
    mean_fde = final_errors.mean()
    metrics['minFDE'] = min_fde.item()
    metrics['meanFDE'] = mean_fde.item()
    
    # Probability calibration (entropy)
    if probabilities is not None:
        entropy = -(probabilities * torch.log(probabilities + 1e-8)).sum(dim=0).mean()
        metrics['probability_entropy'] = entropy.item()
        # Check if probabilities sum to 1
        prob_sum = probabilities.sum(dim=0).mean()
        metrics['probability_sum'] = prob_sum.item()
    else:
        metrics['probability_entropy'] = 0.0
        metrics['probability_sum'] = 0.0
    
    return metrics


def compute_planning_metrics(shared_action, contingent_plans, ego_future_gt, agent_sizes):
    """Compute planning metrics"""
    metrics = {}
    
    if shared_action is None or ego_future_gt is None:
        return {
            'progress': 0.0,
            'jerk': 0.0,
            'acceleration': 0.0,
            'collision_rate': 0.0,
            'planning_error': 0.0
        }
    
    # Progress: distance traveled
    B, T_shared, _ = shared_action.shape
    progress = torch.norm(shared_action[:, -1] - shared_action[:, 0], dim=-1).mean()
    metrics['progress'] = progress.item()
    
    # Jerk and acceleration (comfort metrics)
    if T_shared > 2:
        # Velocities: [B, T_shared-1, 2]
        velocities = shared_action[:, 1:] - shared_action[:, :-1]
        # Accelerations: [B, T_shared-2, 2]
        accelerations = velocities[:, 1:] - velocities[:, :-1]
        metrics['acceleration'] = torch.norm(accelerations, dim=-1).mean().item()
        
        if T_shared > 3:
            # Jerk: [B, T_shared-3, 2]
            jerk = accelerations[:, 1:] - accelerations[:, :-1]
            metrics['jerk'] = torch.norm(jerk, dim=-1).mean().item()
        else:
            metrics['jerk'] = 0.0
    else:
        metrics['jerk'] = 0.0
        metrics['acceleration'] = 0.0
    
    # Planning error: L2 distance to ground truth
    T_gt = ego_future_gt.shape[1]
    min_len = min(T_shared, T_gt)
    planning_error = torch.norm(
        shared_action[:, :min_len] - ego_future_gt[:, :min_len], 
        dim=-1
    ).mean()
    metrics['planning_error'] = planning_error.item()
    
    # Collision rate
    if contingent_plans is not None and agent_sizes is not None:
        # For each batch item, compute collision rate
        collision_rates = []
        for b in range(B):
            if agent_sizes.shape[0] > b:
                # Use first contingent plan as example
                if contingent_plans.shape[1] > 0:  # Check if we have scenarios
                    other_trajs = contingent_plans[b, 0]  # [S, T, 2] or [A, T, 2]
                    if len(other_trajs.shape) == 3:
                        # [A, T, 2] - agent trajectories
                        collision_rate = compute_collision_rate(
                            shared_action[b],
                            other_trajs,
                            agent_sizes[b] if len(agent_sizes.shape) > 1 else agent_sizes
                        )
                        collision_rates.append(collision_rate)
        metrics['collision_rate'] = np.mean(collision_rates) if collision_rates else 0.0
    else:
        metrics['collision_rate'] = 0.0
    
    return metrics


def test_model(model, dataloader, device, config):
    """Run comprehensive testing on the model"""
    all_metrics = defaultdict(list)
    
    print("Running evaluation...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Testing")):
            # Move to device
            point_clouds = [pc.to(device) for pc in batch['point_clouds']]
            agent_histories = batch['agent_histories'].to(device)
            ego_states = batch['ego_states'].to(device)
            goals = batch['goals'].to(device)
            agent_sizes = batch['agent_sizes'].to(device)
            agent_futures = batch['agent_futures'].to(device)
            context_features = batch.get('context_features')
            if context_features is not None:
                context_features = context_features.to(device)
            
            # Forward pass
            outputs = model(
                point_clouds,
                agent_histories,
                ego_states,
                goals,
                context_features=context_features,
                mode='inference'
            )
            
            # Compute metrics for this batch
            B = agent_histories.shape[0]
            A = agent_histories.shape[1]
            
            # Detection metrics
            det_metrics = compute_detection_metrics(
                outputs['detections'],
                agent_sizes,
                A
            )
            for k, v in det_metrics.items():
                all_metrics[k].append(v)
            
            # Forecasting metrics
            fore_metrics = compute_forecasting_metrics(
                outputs['predictions'],
                agent_futures,
                outputs.get('probabilities')
            )
            for k, v in fore_metrics.items():
                all_metrics[k].append(v)
            
            # Planning metrics
            # Get ego future from agent_futures (first agent is ego)
            ego_future_gt = agent_futures[:, 0, :, :]  # [B, T, 2]
            plan_metrics = compute_planning_metrics(
                outputs['shared_action'],
                outputs.get('contingent_plans'),
                ego_future_gt,
                agent_sizes
            )
            for k, v in plan_metrics.items():
                all_metrics[k].append(v)
    
    # Aggregate metrics
    aggregated = {}
    for k, v in all_metrics.items():
        if len(v) > 0:
            aggregated[k] = {
                'mean': float(np.mean(v)),
                'std': float(np.std(v)),
                'min': float(np.min(v)),
                'max': float(np.max(v))
            }
        else:
            aggregated[k] = {'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0}
    
    return aggregated


def print_results(metrics):
    """Print formatted results"""
    print("\n" + "=" * 80)
    print("TEST RESULTS")
    print("=" * 80)
    
    # Detection metrics
    print("\n[DETECTION METRICS]")
    print("-" * 80)
    if 'num_detections' in metrics:
        print(f"Average detections per sample: {metrics['num_detections']['mean']:.2f} ± {metrics['num_detections']['std']:.2f}")
    if 'detection_rate' in metrics:
        print(f"Detection rate: {metrics['detection_rate']['mean']:.4f} ± {metrics['detection_rate']['std']:.4f}")
    
    # Forecasting metrics
    print("\n[FORECASTING METRICS]")
    print("-" * 80)
    if 'minSADE' in metrics:
        print(f"Min SADE: {metrics['minSADE']['mean']:.4f} ± {metrics['minSADE']['std']:.4f} m")
    if 'meanSADE' in metrics:
        print(f"Mean SADE: {metrics['meanSADE']['mean']:.4f} ± {metrics['meanSADE']['std']:.4f} m")
    if 'minFDE' in metrics:
        print(f"Min FDE: {metrics['minFDE']['mean']:.4f} ± {metrics['minFDE']['std']:.4f} m")
    if 'meanFDE' in metrics:
        print(f"Mean FDE: {metrics['meanFDE']['mean']:.4f} ± {metrics['meanFDE']['std']:.4f} m")
    if 'minSASD' in metrics:
        print(f"Min SASD (diversity): {metrics['minSASD']['mean']:.4f} ± {metrics['minSASD']['std']:.4f} m")
    if 'meanSASD' in metrics:
        print(f"Mean SASD (diversity): {metrics['meanSASD']['mean']:.4f} ± {metrics['meanSASD']['std']:.4f} m")
    if 'probability_entropy' in metrics:
        print(f"Probability entropy: {metrics['probability_entropy']['mean']:.4f} ± {metrics['probability_entropy']['std']:.4f}")
    
    # Planning metrics
    print("\n[PLANNING METRICS]")
    print("-" * 80)
    if 'progress' in metrics:
        print(f"Progress (distance): {metrics['progress']['mean']:.4f} ± {metrics['progress']['std']:.4f} m")
    if 'planning_error' in metrics:
        print(f"Planning error: {metrics['planning_error']['mean']:.4f} ± {metrics['planning_error']['std']:.4f} m")
    if 'collision_rate' in metrics:
        print(f"Collision rate: {metrics['collision_rate']['mean']:.4f} ± {metrics['collision_rate']['std']:.4f}")
    if 'jerk' in metrics:
        print(f"Jerk (comfort): {metrics['jerk']['mean']:.4f} ± {metrics['jerk']['std']:.4f} m/s³")
    if 'acceleration' in metrics:
        print(f"Acceleration: {metrics['acceleration']['mean']:.4f} ± {metrics['acceleration']['std']:.4f} m/s²")
    
    print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(description='Test LookOut model')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--data_root', type=str, default=None,
                       help='Path to dataset root (overrides config)')
    parser.add_argument('--split', type=str, default='mini_val',
                       choices=['mini_train', 'mini_val', 'train', 'val', 'test'],
                       help='Dataset split to test on')
    parser.add_argument('--output', type=str, default='test_results.json',
                       help='Path to save test results')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size (overrides config)')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Update data root if provided
    if args.data_root:
        config['data']['data_root'] = args.data_root
    
    # Update batch size if provided
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    
    # Setup device
    use_cuda = config['device']['cuda'] and torch.cuda.is_available()
    device = torch.device(f'cuda:{config["device"]["gpu_ids"][0]}' if use_cuda else 'cpu')
    print(f"Using device: {device}")
    if use_cuda:
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    
    # Load model
    print(f"\nLoading model from {args.checkpoint}...")
    model = load_model(args.checkpoint, config, device)
    
    # Determine dataset type and version
    dataset_type = config['data'].get('dataset_type', 'nuscenes')
    version = config['data'].get('version', 'v1.0-mini')
    
    # Create data loader
    print(f"\nCreating data loader for split: {args.split}")
    test_loader = create_dataloader(
        config['data']['data_root'],
        split=args.split,
        batch_size=config['training']['batch_size'],
        num_workers=config['data']['num_workers'],
        shuffle=False,
        pin_memory=config['data']['pin_memory'],
        dataset_type=dataset_type,
        version=version,
        history_horizon=config['model']['forecasting']['history_horizon'],
        future_horizon=config['model']['forecasting']['prediction_horizon']
    )
    
    print(f"Test dataset size: {len(test_loader.dataset)} samples")
    print(f"Number of batches: {len(test_loader)}")
    
    # Run testing
    metrics = test_model(model, test_loader, device, config)
    
    # Print results
    print_results(metrics)
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to JSON-serializable format
    results = {
        'checkpoint': args.checkpoint,
        'split': args.split,
        'dataset_size': len(test_loader.dataset),
        'metrics': {k: v['mean'] for k, v in metrics.items()},
        'detailed_metrics': metrics
    }
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")


if __name__ == '__main__':
    main()

