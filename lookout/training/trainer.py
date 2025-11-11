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
        use_cuda = config['device']['cuda'] and torch.cuda.is_available()
        if use_cuda:
            self.device = torch.device(f'cuda:{config["device"]["gpu_ids"][0]}')
            print(f'Using GPU: {self.device}')
            print(f'GPU Name: {torch.cuda.get_device_name(self.device)}')
            # Enable memory-efficient attention and other optimizations
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
        else:
            self.device = torch.device('cpu')
            print('Using CPU (CUDA not available)')
        self.model.to(self.device)
        
        # Mixed precision training for memory efficiency
        # NOTE: Currently disabled due to scaler assertion error
        # The error "No inf checks recorded for this optimizer" occurs when
        # batches are skipped before backward() is called, leaving scaler in invalid state
        use_amp_config = config['training'].get('use_amp', False)  # Default to False for now
        # Handle string 'false' from YAML
        if isinstance(use_amp_config, str):
            self.use_amp = use_amp_config.lower() in ('true', '1', 'yes')
        else:
            self.use_amp = bool(use_amp_config)
        if self.use_amp and use_cuda:
            self.scaler = torch.cuda.amp.GradScaler()
            print('Mixed precision training enabled')
        else:
            self.scaler = None
            if use_cuda:
                print('Mixed precision training disabled (using full precision)')
        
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
            
            # Forward pass with mixed precision
            self.optimizer.zero_grad()
            
            # Clear cache periodically (less frequent to reduce overhead)
            if batch_idx % 50 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Debug: Print batch info
            if batch_idx == 0:
                print(f"Starting batch 0, use_amp={self.use_amp}, scaler={self.scaler is not None}")
            
            if self.use_amp and self.scaler is not None:
                # Mixed precision forward pass
                with torch.cuda.amp.autocast():
                    outputs = self.model(
                        batch['point_clouds'],
                        batch['agent_histories'],
                        batch['ego_states'],
                        batch['goals'],
                        context_features=batch.get('context_features'),
                        mode='train',
                        agent_futures=batch['agent_futures']  # Pass ground truth futures for training
                    )
                    
                    # Compute loss
                    targets = {
                        'agent_futures': batch['agent_futures'],
                        'ego_future': batch['agent_futures'][:, 0],  # Ego is first agent
                    }
                    
                    losses = self.criterion(outputs, targets)
                
                # Check for NaN/inf loss before backward
                loss_value = losses['total']
                if torch.isnan(loss_value) or torch.isinf(loss_value):
                    print(f"Warning: NaN/Inf loss detected at batch {batch_idx}, skipping batch...")
                    self.optimizer.zero_grad()
                    continue
                
                # Backward pass with scaler
                self.scaler.scale(loss_value).backward()
                
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                
                # Check for NaN gradients after unscale
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['training']['gradient_clip']
                )
                
                # Check for NaN/inf gradients
                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    print(f"Warning: NaN/Inf gradients detected at batch {batch_idx} (grad_norm: {grad_norm:.4f}), skipping...")
                    # Scaler will skip optimizer step automatically if inf detected
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    continue
                
                # Normal step - scaler will automatically skip if inf detected
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard precision
                outputs = self.model(
                    batch['point_clouds'],
                    batch['agent_histories'],
                    batch['ego_states'],
                    batch['goals'],
                    context_features=batch.get('context_features'),
                    mode='train',
                    agent_futures=batch['agent_futures']
                )
                
                # Compute loss
                targets = {
                    'agent_futures': batch['agent_futures'],
                    'ego_future': batch['agent_futures'][:, 0],
                }
                
                losses = self.criterion(outputs, targets)
                
                # Check for NaN before backward
                if torch.isnan(losses['total']) or torch.isinf(losses['total']):
                    print(f"Warning: NaN/Inf loss detected at batch {batch_idx}, skipping...")
                    continue
                
                # Backward pass
                losses['total'].backward()
                
                # Gradient clipping
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['training']['gradient_clip']
                )
                
                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    print(f"Warning: NaN/Inf gradients detected at batch {batch_idx}, skipping...")
                    self.optimizer.zero_grad()
                    continue
                
                self.optimizer.step()
            
            # Update metrics (before deleting losses)
            loss_value = losses['total'].item()
            total_loss += loss_value
            loss_dict = {}
            for k, v in losses.items():
                if isinstance(v, torch.Tensor):
                    if k not in loss_components:
                        loss_components[k] = 0.0
                    loss_components[k] += v.item()
                    loss_dict[k] = v.item()
            
            # Detailed loss component logging (every 10 batches)
            if batch_idx % 10 == 0:
                # Extract forecasting details if available
                fore_details_str = ""
                if 'forecasting_reconstruction' in loss_dict:
                    fore_details_str = f", Recon: {loss_dict.get('forecasting_reconstruction', 0):.2f}, "
                    fore_details_str += f"Div: {loss_dict.get('forecasting_diversity', 0):.4f}, "
                    fore_details_str += f"KL: {loss_dict.get('forecasting_kl', 0):.4f}"
                print(f"Batch {batch_idx} - Total: {loss_value:.2f}{fore_details_str}")
            
            # Update progress bar
            pbar.set_postfix({'loss': loss_value})
            
            # Log to tensorboard
            global_step = self.current_epoch * len(self.train_loader) + batch_idx
            for k, v in loss_dict.items():
                self.writer.add_scalar(f'train/{k}', v, global_step)
            
            # Clear intermediate tensors
            del outputs, losses
        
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
            
            # Validate every 3 epochs (or on last epoch)
            if epoch % 3 == 0 or epoch == num_epochs - 1:
                val_loss, val_components = self.validate()
            else:
                val_loss, val_components = None, None
            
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
            
            val_loss_str = f'{val_loss:.4f}' if val_loss is not None else 'N/A'
            print(f'Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss_str}')
        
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

