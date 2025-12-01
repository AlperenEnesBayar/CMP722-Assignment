"""
Configuration file for unsupervised training hyperparameters and settings.
"""

import torch
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainingConfig:
    """
    Configuration class for training hyperparameters.
    """
    
    # Data settings
    data_root: str = './data'
    batch_size: int = 256
    num_workers: int = 4
    
    # Model settings
    projection_dim: int = 128
    hidden_dim: int = 512
    
    # Training settings
    num_epochs: int = 100
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    
    # Loss settings
    temperature: float = 0.5
    loss_type: str = 'ntxent'  # 'ntxent' or 'infonce'
    
    # Scheduler settings
    use_scheduler: bool = True
    scheduler_type: str = 'cosine'  # 'cosine' or 'step'
    eta_min: float = 0
    
    # Logging and checkpointing
    log_interval: int = 10
    save_interval: int = 10  # Save checkpoint every N epochs
    checkpoint_dir: str = './checkpoints'
    
    # Device settings
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    seed: int = 42
    
    # Experiment settings
    experiment_name: str = 'simclr_resnet34_stl10'
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.loss_type not in ['ntxent', 'infonce']:
            raise ValueError(f"Invalid loss_type: {self.loss_type}")
        
        if self.scheduler_type not in ['cosine', 'step']:
            raise ValueError(f"Invalid scheduler_type: {self.scheduler_type}")
        
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        
        if self.num_epochs <= 0:
            raise ValueError(f"num_epochs must be positive, got {self.num_epochs}")
    
    def to_dict(self):
        """Convert config to dictionary."""
        return {
            'data_root': self.data_root,
            'batch_size': self.batch_size,
            'num_workers': self.num_workers,
            'projection_dim': self.projection_dim,
            'hidden_dim': self.hidden_dim,
            'num_epochs': self.num_epochs,
            'learning_rate': self.learning_rate,
            'weight_decay': self.weight_decay,
            'temperature': self.temperature,
            'loss_type': self.loss_type,
            'use_scheduler': self.use_scheduler,
            'scheduler_type': self.scheduler_type,
            'eta_min': self.eta_min,
            'log_interval': self.log_interval,
            'save_interval': self.save_interval,
            'checkpoint_dir': self.checkpoint_dir,
            'device': self.device,
            'seed': self.seed,
            'experiment_name': self.experiment_name
        }
    
    def print_config(self):
        """Print configuration in a formatted way."""
        print("=" * 60)
        print("Training Configuration")
        print("=" * 60)
        print("\nData Settings:")
        print(f"  Data root: {self.data_root}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Num workers: {self.num_workers}")
        
        print("\nModel Settings:")
        print(f"  Projection dim: {self.projection_dim}")
        print(f"  Hidden dim: {self.hidden_dim}")
        
        print("\nTraining Settings:")
        print(f"  Num epochs: {self.num_epochs}")
        print(f"  Learning rate: {self.learning_rate}")
        print(f"  Weight decay: {self.weight_decay}")
        
        print("\nLoss Settings:")
        print(f"  Temperature: {self.temperature}")
        print(f"  Loss type: {self.loss_type}")
        
        print("\nScheduler Settings:")
        print(f"  Use scheduler: {self.use_scheduler}")
        print(f"  Scheduler type: {self.scheduler_type}")
        print(f"  Eta min: {self.eta_min}")
        
        print("\nLogging Settings:")
        print(f"  Log interval: {self.log_interval}")
        print(f"  Save interval: {self.save_interval}")
        print(f"  Checkpoint dir: {self.checkpoint_dir}")
        
        print("\nDevice Settings:")
        print(f"  Device: {self.device}")
        print(f"  Seed: {self.seed}")
        
        print("\nExperiment:")
        print(f"  Name: {self.experiment_name}")
        print("=" * 60)


# Predefined configurations for different scenarios

def get_quick_test_config():
    """
    Configuration for quick testing (small epochs, small batch).
    """
    return TrainingConfig(
        num_epochs=2,
        batch_size=32,
        num_workers=2,
        save_interval=1,
        experiment_name='quick_test'
    )


def get_full_training_config():
    """
    Configuration for full training with recommended hyperparameters.
    """
    return TrainingConfig(
        num_epochs=100,
        batch_size=256,
        num_workers=4,
        learning_rate=3e-4,
        temperature=0.5,
        save_interval=10,
        experiment_name='simclr_full_training'
    )


def get_large_batch_config():
    """
    Configuration for large batch training (requires more memory).
    """
    return TrainingConfig(
        num_epochs=200,
        batch_size=512,
        num_workers=8,
        learning_rate=4.8e-4,  # Scale with batch size
        temperature=0.5,
        save_interval=20,
        experiment_name='simclr_large_batch'
    )


if __name__ == '__main__':
    # Test configurations
    print("Default Configuration:")
    config = TrainingConfig()
    config.print_config()
    
    print("\n\nQuick Test Configuration:")
    test_config = get_quick_test_config()
    test_config.print_config()
