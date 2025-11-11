"""Training utilities for LookOut"""

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import os
from pathlib import Path

from ..models import LookOut
from .losses import LookOutLoss


class Trainer:
    """Trainer for LookOut model"""
    
    def __init__(self, config, model, train_loader, val_loader=None):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Setup device
        self.device = torch.device('cuda' if config['device']['cuda'] and torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Loss function
        self.criterion = LookOutLoss(config)
        
        # Optimizer
        train_cfg = config['training']
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=train_cfg['learning_rate'],
            weight_decay=train_cfg['weight_decay']
        )
        
        # Scheduler
        if train_cfg['scheduler'] == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=train_cfg['num_epochs'],
                eta_min=train_cfg['learning_rate'] * 0.01
            )
        else:
            self.scheduler = None
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir='runs/lookout')
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        loss_components = {}
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch}')
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            batch = self._to_device(batch)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            outputs = self.model(
                batch['point_clouds'],
                batch['agent_histories'],
                batch['ego_states'],
                batch['goals'],
                context_features=batch.get('context_features'),
                mode='train'
            )
            
            # Compute loss
            targets = {
                'agent_futures': batch['agent_futures'],
                'ego_future': batch['agent_futures'][:, 0],  # Ego is first agent
            }
            
            losses = self.criterion(outputs, targets)
            
            # Backward pass
            losses['total'].backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config['training']['gradient_clip']
            )
            
            self.optimizer.step()
            
            # Update metrics
            total_loss += losses['total'].item()
            for k, v in losses.items():
                if isinstance(v, torch.Tensor):
                    if k not in loss_components:
                        loss_components[k] = 0.0
                    loss_components[k] += v.item()
            
            # Update progress bar
            pbar.set_postfix({'loss': losses['total'].item()})
            
            # Log to tensorboard
            global_step = self.current_epoch * len(self.train_loader) + batch_idx
            for k, v in losses.items():
                if isinstance(v, torch.Tensor):
                    self.writer.add_scalar(f'train/{k}', v.item(), global_step)
        
        # Average losses
        avg_loss = total_loss / len(self.train_loader)
        for k in loss_components:
            loss_components[k] /= len(self.train_loader)
        
        return avg_loss, loss_components
    
    def validate(self):
        """Validate model"""
        if self.val_loader is None:
            return None, None
        
        self.model.eval()
        total_loss = 0.0
        loss_components = {}
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                batch = self._to_device(batch)
                
                outputs = self.model(
                    batch['point_clouds'],
                    batch['agent_histories'],
                    batch['ego_states'],
                    batch['goals'],
                    context_features=batch.get('context_features'),
                    mode='inference'
                )
                
                targets = {
                    'agent_futures': batch['agent_futures'],
                    'ego_future': batch['agent_futures'][:, 0],
                }
                
                losses = self.criterion(outputs, targets)
                
                total_loss += losses['total'].item()
                for k, v in losses.items():
                    if isinstance(v, torch.Tensor):
                        if k not in loss_components:
                            loss_components[k] = 0.0
                        loss_components[k] += v.item()
        
        avg_loss = total_loss / len(self.val_loader)
        for k in loss_components:
            loss_components[k] /= len(self.val_loader)
        
        return avg_loss, loss_components
    
    def train(self, num_epochs, save_dir='checkpoints'):
        """Train model"""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_components = self.train_epoch()
            
            # Validate
            val_loss, val_components = self.validate()
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step()
            
            # Log epoch metrics
            self.writer.add_scalar('epoch/train_loss', train_loss, epoch)
            if val_loss is not None:
                self.writer.add_scalar('epoch/val_loss', val_loss, epoch)
            
            # Save checkpoint
            if val_loss is not None and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(save_dir / 'best_model.pth')
            
            # Save latest
            self.save_checkpoint(save_dir / 'latest_model.pth')
            
            print(f'Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f if val_loss else "N/A"}')
        
        self.writer.close()
    
    def save_checkpoint(self, path):
        """Save model checkpoint"""
        torch.save({
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }, path)
    
    def load_checkpoint(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
    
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

