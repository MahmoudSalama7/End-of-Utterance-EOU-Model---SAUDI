"""
Training Script for Arabic EOU Detection Model

This script handles the complete training pipeline including:
- Data loading
- Model training with mixed precision
- Evaluation
- Checkpointing
- Logging to Weights & Biases
"""

import os
import json
import yaml
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import wandb

from model_architecture import ArabicEOUModel, ArabicEOUTokenizer


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EOUDataset(Dataset):
    """Dataset for EOU detection."""
    
    def __init__(self, data_path: str, tokenizer: ArabicEOUTokenizer, max_length: int = 128):
        """
        Initialize dataset.
        
        Args:
            data_path: Path to JSON data file
            tokenizer: Tokenizer instance
            max_length: Maximum sequence length
        """
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Combine context and text if context exists
        if item.get('context'):
            full_text = item['context'] + " " + item['text']
        else:
            full_text = item['text']
        
        # Tokenize
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'label': torch.tensor(item['label'], dtype=torch.float)
        }


class Trainer:
    """Trainer for Arabic EOU model."""
    
    def __init__(self, config: Dict):
        """Initialize trainer with configuration."""
        self.config = config
        
        # Set device
        self.device = torch.device(
            config['device'] if torch.cuda.is_available() else 'cpu'
        )
        print(f"Using device: {self.device}")
        
        # Initialize tokenizer and model
        self.tokenizer = ArabicEOUTokenizer(config['model_name'])
        self.model = ArabicEOUModel(
            model_name=config['model_name'],
            hidden_size=config['hidden_size'],
            dropout=config['dropout'],
            freeze_encoder=config['freeze_encoder']
        ).to(self.device)
        
        # Load datasets
        self.train_dataset = EOUDataset(
            os.path.join(config['data_dir'], 'train.json'),
            self.tokenizer,
            config['max_length']
        )
        self.val_dataset = EOUDataset(
            os.path.join(config['data_dir'], 'val.json'),
            self.tokenizer,
            config['max_length']
        )
        
        # Create data loaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=0  # Set to 0 for Windows compatibility
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=0
        )
        
        # Initialize optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # Learning rate scheduler
        total_steps = len(self.train_loader) * config['num_epochs']
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=config['warmup_steps'],
            num_training_steps=total_steps
        )
        
        # Loss function
        self.criterion = nn.BCELoss()
        
        # Mixed precision training
        self.use_amp = config['mixed_precision'] and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None
        
        # Tracking
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        # Create checkpoint directory
        Path(config['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
        
        # Initialize Weights & Biases
        if config['use_wandb']:
            wandb.init(
                project=config['wandb_project'],
                entity=config.get('wandb_entity'),
                config=config
            )
            wandb.watch(self.model, log='all')
    
    def train_epoch(self, epoch: int):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.config['num_epochs']}")
        
        for batch in pbar:
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['label'].to(self.device).unsqueeze(1)
            
            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    outputs = self.model(input_ids, attention_mask)
                    loss = self.criterion(outputs, labels)
            else:
                outputs = self.model(input_ids, attention_mask)
                loss = self.criterion(outputs, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['max_grad_norm']
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['max_grad_norm']
                )
                self.optimizer.step()
            
            self.scheduler.step()
            
            # Track metrics
            total_loss += loss.item()
            predictions = (outputs > 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'acc': correct / total
            })
            
            # Log to wandb
            if self.config['use_wandb'] and self.global_step % self.config['log_interval'] == 0:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/accuracy': correct / total,
                    'train/learning_rate': self.scheduler.get_last_lr()[0]
                }, step=self.global_step)
            
            # Evaluate periodically
            if self.global_step % self.config['eval_interval'] == 0:
                val_metrics = self.evaluate()
                self.model.train()  # Back to training mode
                
                # Check for improvement
                if val_metrics['loss'] < self.best_val_loss - self.config['early_stopping_min_delta']:
                    self.best_val_loss = val_metrics['loss']
                    self.patience_counter = 0
                    self.save_checkpoint('best_model.pt')
                else:
                    self.patience_counter += 1
            
            # Save checkpoint periodically
            if self.global_step % self.config['save_interval'] == 0:
                self.save_checkpoint(f'checkpoint_step_{self.global_step}.pt')
            
            self.global_step += 1
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = correct / total
        
        return {'loss': avg_loss, 'accuracy': accuracy}
    
    def evaluate(self):
        """Evaluate on validation set."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Evaluating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device).unsqueeze(1)
                
                outputs = self.model(input_ids, attention_mask)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                predictions = (outputs > 0.5).float()
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct / total
        
        # Calculate additional metrics
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        
        tp = ((all_predictions == 1) & (all_labels == 1)).sum()
        fp = ((all_predictions == 1) & (all_labels == 0)).sum()
        fn = ((all_predictions == 0) & (all_labels == 1)).sum()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics = {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
        print(f"\nValidation Metrics:")
        print(f"  Loss: {avg_loss:.4f}")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1: {f1:.4f}\n")
        
        if self.config['use_wandb']:
            wandb.log({
                'val/loss': avg_loss,
                'val/accuracy': accuracy,
                'val/precision': precision,
                'val/recall': recall,
                'val/f1': f1
            }, step=self.global_step)
        
        return metrics
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        checkpoint_path = os.path.join(self.config['checkpoint_dir'], filename)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")
    
    def train(self):
        """Main training loop."""
        print("Starting training...")
        print(f"Train samples: {len(self.train_dataset)}")
        print(f"Val samples: {len(self.val_dataset)}")
        
        for epoch in range(self.config['num_epochs']):
            # Train epoch
            train_metrics = self.train_epoch(epoch)
            
            print(f"\nEpoch {epoch+1} Training Metrics:")
            print(f"  Loss: {train_metrics['loss']:.4f}")
            print(f"  Accuracy: {train_metrics['accuracy']:.4f}")
            
            # Evaluate
            val_metrics = self.evaluate()
            
            # Early stopping check
            if self.patience_counter >= self.config['early_stopping_patience']:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
        
        print("\nTraining complete!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        
        if self.config['use_wandb']:
            wandb.finish()


def main():
    parser = argparse.ArgumentParser(description='Train Arabic EOU Detection Model')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set seed
    set_seed(config['seed'])
    
    # Create trainer and train
    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
