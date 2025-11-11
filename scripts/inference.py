"""Inference script for LookOut"""

import argparse
import torch
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from lookout.models import LookOut
from lookout.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description='Run LookOut inference')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--point_cloud', type=str, default=None,
                       help='Path to point cloud file (optional, will use dummy data if not provided)')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Setup device
    device = torch.device('cuda' if config['device']['cuda'] and torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Create model
    model = LookOut(config)
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Prepare dummy input data
    print('Preparing input data...')
    
    # Point cloud (dummy)
    if args.point_cloud:
        # In practice, would load from file
        point_clouds = [torch.randn(10000, 4).float().to(device)]
    else:
        point_clouds = [torch.randn(10000, 4).float().to(device)]
    
    # Agent histories (dummy)
    batch_size = 1
    num_agents = 5
    hist_length = 10
    agent_histories = torch.randn(batch_size, num_agents, hist_length, 2).float().to(device)
    
    # Ego state
    ego_state = torch.randn(batch_size, 2).float().to(device)
    
    # Goal
    goal = torch.randn(batch_size, 2).float().to(device)
    
    # Run inference
    print('Running inference...')
    with torch.no_grad():
        outputs = model(
            point_clouds,
            agent_histories,
            ego_state,
            goal,
            mode='inference'
        )
    
    # Print results
    print('\nInference Results:')
    print('=' * 50)
    print(f'Number of detections: {len(outputs["detections"])}')
    print(f'Predictions shape: {outputs["predictions"].shape}')
    print(f'Probabilities shape: {outputs["probabilities"].shape}')
    print(f'Shared action shape: {outputs["shared_action"].shape}')
    print(f'Contingent plans shape: {outputs["contingent_plans"].shape}')
    print('=' * 50)


if __name__ == '__main__':
    main()

