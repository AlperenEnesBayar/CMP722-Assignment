"""
Training loop for unsupervised contrastive learning.
Handles the main training process with optimizer, scheduler, and logging.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import time


class Trainer:
    """
    Trainer class for SimCLR unsupervised learning.
    """
    
    def __init__(
        self,
        model,
        train_loader,
        criterion,
        optimizer,
        scheduler=None,
        device='cuda',
        log_interval=10
    ):
        """
        Args:
            model: SimCLR model
            train_loader: DataLoader for training data
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler (optional)
            device: Device to train on
            log_interval: Interval for logging (in batches)
        """
        self.model = model
        self.train_loader = train_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.log_interval = log_interval
        
        self.current_epoch = 0
        self.global_step = 0
        self.train_losses = []
        
    def train_epoch(self):
        """
        Train for one epoch.
        
        Returns:
            avg_loss: Average loss for the epoch
        """
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.current_epoch + 1}",
            leave=True
        )
        
        for batch_idx, (view1, view2, _) in enumerate(progress_bar):
            # Move data to device
            view1 = view1.to(self.device, non_blocking=True)
            view2 = view2.to(self.device, non_blocking=True)
            
            # Forward pass for both views
            _, z1 = self.model(view1)
            _, z2 = self.model(view2)
            
            # Compute loss
            loss = self.criterion(z1, z2)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1
            
            # Update progress bar
            if batch_idx % self.log_interval == 0:
                avg_loss = total_loss / num_batches
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg_loss': f'{avg_loss:.4f}',
                    'lr': f'{self.optimizer.param_groups[0]["lr"]:.6f}'
                })
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def train(self, num_epochs):
        """
        Train for multiple epochs.
        
        Args:
            num_epochs: Number of epochs to train
        
        Returns:
            train_losses: List of average losses per epoch
        """
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Total batches per epoch: {len(self.train_loader)}")
        print("-" * 50)
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            epoch_start_time = time.time()
            
            # Train one epoch
            avg_loss = self.train_epoch()
            self.train_losses.append(avg_loss)
            
            # Update learning rate
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Calculate epoch time
            epoch_time = time.time() - epoch_start_time
            
            # Print epoch summary
            print(f"\nEpoch {epoch + 1}/{num_epochs} Summary:")
            print(f"  Average Loss: {avg_loss:.4f}")
            print(f"  Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            print(f"  Epoch Time: {epoch_time:.2f}s")
            print("-" * 50)
        
        print("Training completed!")
        return self.train_losses
    
    def get_state_dict(self):
        """
        Get the current state of the trainer for checkpointing.
        
        Returns:
            state_dict: Dictionary containing model, optimizer, scheduler states
        """
        state_dict = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses
        }
        
        if self.scheduler is not None:
            state_dict['scheduler_state_dict'] = self.scheduler.state_dict()
        
        return state_dict
    
    def load_state_dict(self, state_dict):
        """
        Load trainer state from checkpoint.
        
        Args:
            state_dict: Dictionary containing saved states
        """
        self.current_epoch = state_dict['epoch']
        self.global_step = state_dict['global_step']
        self.model.load_state_dict(state_dict['model_state_dict'])
        self.optimizer.load_state_dict(state_dict['optimizer_state_dict'])
        self.train_losses = state_dict['train_losses']
        
        if self.scheduler is not None and 'scheduler_state_dict' in state_dict:
            self.scheduler.load_state_dict(state_dict['scheduler_state_dict'])


def create_optimizer(model, learning_rate=3e-4, weight_decay=1e-4):
    """
    Create optimizer for training.
    
    Args:
        model: Model to optimize
        learning_rate: Learning rate
        weight_decay: Weight decay for regularization
    
    Returns:
        optimizer: Adam optimizer
    """
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    return optimizer


def create_scheduler(optimizer, num_epochs, eta_min=0):
    """
    Create learning rate scheduler.
    
    Args:
        optimizer: Optimizer to schedule
        num_epochs: Total number of training epochs
        eta_min: Minimum learning rate
    
    Returns:
        scheduler: Cosine annealing scheduler
    """
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=eta_min
    )
    return scheduler


if __name__ == '__main__':
    # Test the trainer with dummy data
    from model import get_model
    from loss import get_loss_function
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create model and loss
    model = get_model(projection_dim=128, device=device)
    criterion = get_loss_function(loss_type='ntxent', temperature=0.5, device=device)
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(model, learning_rate=3e-4)
    scheduler = create_scheduler(optimizer, num_epochs=10)
    
    print("Trainer components created successfully!")
    print(f"Optimizer: {type(optimizer).__name__}")
    print(f"Scheduler: {type(scheduler).__name__}")
