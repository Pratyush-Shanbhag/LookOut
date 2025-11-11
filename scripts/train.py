"""Training script for LookOut"""

import argparse
import yaml
import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from lookout.models import LookOut
from lookout.data import create_dataloader
from lookout.training import Trainer
from lookout.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description='Train LookOut model')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to config file')
    parser.add_argument('--data_root', type=str, required=True,
                       help='Path to dataset root')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Update data root if provided
    if args.data_root:
        config['data']['data_root'] = args.data_root
    
    # Create data loaders
    train_loader = create_dataloader(
        config['data']['data_root'],
        split='train',
        batch_size=config['training']['batch_size'],
        num_workers=config['data']['num_workers'],
        shuffle=True,
        pin_memory=config['data']['pin_memory']
    )
    
    val_loader = create_dataloader(
        config['data']['data_root'],
        split='val',
        batch_size=config['training']['batch_size'],
        num_workers=config['data']['num_workers'],
        shuffle=False,
        pin_memory=config['data']['pin_memory']
    )
    
    # Create model
    model = LookOut(config)
    
    # Create trainer
    trainer = Trainer(config, model, train_loader, val_loader)
    
    # Resume from checkpoint if provided
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train(
        num_epochs=config['training']['num_epochs'],
        save_dir='checkpoints'
    )


if __name__ == '__main__':
    main()

