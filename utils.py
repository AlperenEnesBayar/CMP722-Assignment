"""
Utils module for checkpointing, logging, and other helper functions.
"""

import torch
import os
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def save_checkpoint(state_dict, checkpoint_dir, filename='checkpoint.pth', is_best=False):
    """
    Save a checkpoint to disk.
    
    Args:
        state_dict: Dictionary containing model and optimizer states
        checkpoint_dir: Directory to save the checkpoint
        filename: Name of the checkpoint file
        is_best: Whether this is the best model so far
    """
    # Create checkpoint directory if it doesn't exist
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Save checkpoint
    checkpoint_path = os.path.join(checkpoint_dir, filename)
    torch.save(state_dict, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")
    
    # If this is the best model, save a copy
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'best_model.pth')
        torch.save(state_dict, best_path)
        print(f"Best model saved to {best_path}")


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    """
    Load a checkpoint from disk.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        model: Model to load state into
        optimizer: Optimizer to load state into (optional)
        scheduler: Scheduler to load state into (optional)
    
    Returns:
        state_dict: Dictionary containing saved states
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"Loading checkpoint from {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location='cpu')
    
    # Load model state
    model.load_state_dict(state_dict['model_state_dict'])
    
    # Load optimizer state if provided
    if optimizer is not None and 'optimizer_state_dict' in state_dict:
        optimizer.load_state_dict(state_dict['optimizer_state_dict'])
    
    # Load scheduler state if provided
    if scheduler is not None and 'scheduler_state_dict' in state_dict:
        scheduler.load_state_dict(state_dict['scheduler_state_dict'])
    
    print(f"Loaded checkpoint from epoch {state_dict.get('epoch', 'unknown')}")
    
    return state_dict


def save_config(config, save_dir):
    """
    Save configuration to JSON file.
    
    Args:
        config: TrainingConfig object
        save_dir: Directory to save the config
    """
    os.makedirs(save_dir, exist_ok=True)
    config_path = os.path.join(save_dir, 'config.json')
    
    with open(config_path, 'w') as f:
        json.dump(config.to_dict(), f, indent=4)
    
    print(f"Configuration saved to {config_path}")


def load_config(config_path):
    """
    Load configuration from JSON file.
    
    Args:
        config_path: Path to the config JSON file
    
    Returns:
        config_dict: Dictionary containing configuration
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config_dict = json.load(f)
    
    print(f"Configuration loaded from {config_path}")
    return config_dict


def plot_training_curves(train_losses, save_path=None):
    """
    Plot training loss curves.
    
    Args:
        train_losses: List of training losses per epoch
        save_path: Path to save the plot (optional)
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training Loss Curve', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curve saved to {save_path}")
    
    plt.close()


def set_seed(seed=42):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    print(f"Random seed set to {seed}")


def count_parameters(model):
    """
    Count the number of parameters in a model.
    
    Args:
        model: PyTorch model
    
    Returns:
        total_params: Total number of parameters
        trainable_params: Number of trainable parameters
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return total_params, trainable_params


def get_device_info():
    """
    Get information about available devices.
    
    Returns:
        device_info: Dictionary containing device information
    """
    device_info = {
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'cuda_current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
        'cuda_device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    }
    
    return device_info


def print_device_info():
    """
    Print information about available devices.
    """
    info = get_device_info()
    
    print("=" * 60)
    print("Device Information")
    print("=" * 60)
    print(f"CUDA Available: {info['cuda_available']}")
    
    if info['cuda_available']:
        print(f"CUDA Device Count: {info['cuda_device_count']}")
        print(f"Current CUDA Device: {info['cuda_current_device']}")
        print(f"Device Name: {info['cuda_device_name']}")
    else:
        print("No CUDA devices available. Using CPU.")
    
    print("=" * 60)


class AverageMeter:
    """
    Computes and stores the average and current value.
    Useful for tracking metrics during training.
    """
    
    def __init__(self, name='metric'):
        self.name = name
        self.reset()
    
    def reset(self):
        """Reset all statistics."""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        """
        Update statistics.
        
        Args:
            val: Current value
            n: Number of samples
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"


if __name__ == '__main__':
    # Test utility functions
    print_device_info()
    
    # Test seed setting
    set_seed(42)
    
    # Test AverageMeter
    meter = AverageMeter('loss')
    for i in range(10):
        meter.update(1.0 / (i + 1))
    print(f"\n{meter}")
