"""Evaluation script for LookOut"""

import argparse
import yaml
import torch
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

from lookout.models import LookOut
from lookout.data import create_dataloader
from lookout.evaluation import Evaluator
from lookout.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description='Evaluate LookOut model')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--data_root', type=str, required=True,
                       help='Path to dataset root')
    parser.add_argument('--split', type=str, default='test',
                       choices=['train', 'val', 'test'],
                       help='Dataset split to evaluate on')
    parser.add_argument('--output', type=str, default='results.json',
                       help='Path to save evaluation results')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Update data root if provided
    if args.data_root:
        config['data']['data_root'] = args.data_root
    
    # Setup device
    device = torch.device('cuda' if config['device']['cuda'] and torch.cuda.is_available() else 'cpu')
    
    # Determine dataset type and version
    dataset_type = config['data'].get('dataset_type', 'nuscenes')
    version = config['data'].get('version', 'v1.0-mini')
    
    # Map split names for nuScenes
    if dataset_type == 'nuscenes':
        if args.split == 'test':
            split = 'mini_val'  # Use mini_val as test for mini dataset
        elif args.split == 'val':
            split = 'mini_val'
        else:
            split = 'mini_train'
    else:
        split = args.split
    
    # Create data loader
    test_loader = create_dataloader(
        config['data']['data_root'],
        split=split,
        batch_size=config['training']['batch_size'],
        num_workers=config['data']['num_workers'],
        shuffle=False,
        pin_memory=config['data']['pin_memory'],
        dataset_type=dataset_type,
        version=version,
        history_horizon=config['model']['forecasting']['history_horizon'],
        future_horizon=config['model']['forecasting']['prediction_horizon']
    )
    
    # Create model
    model = LookOut(config)
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    # Create evaluator
    evaluator = Evaluator(config, model, test_loader, device)
    
    # Evaluate
    print('Running evaluation...')
    metrics = evaluator.evaluate()
    
    # Print results
    print('\nEvaluation Results:')
    print('=' * 50)
    for k, v in metrics.items():
        print(f'{k}: {v:.4f}')
    print('=' * 50)
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f'\nResults saved to {args.output}')


if __name__ == '__main__':
    main()

