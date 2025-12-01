"""
Main entry point for unsupervised training of ResNet34 on STL-10 dataset.
Orchestrates the entire training pipeline.
"""

import torch
import argparse
import os
from pathlib import Path

from config import TrainingConfig, get_quick_test_config, get_full_training_config
from dataloader import get_stl10_dataloaders
from model import get_model
from loss import get_loss_function
from train import Trainer, create_optimizer, create_scheduler
from utils import (
    save_checkpoint, 
    save_config, 
    plot_training_curves,
    set_seed,
    print_device_info,
    count_parameters
)


def parse_args():
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser(
        description='Unsupervised training of ResNet34 on STL-10 using SimCLR'
    )
    
    # Config selection
    parser.add_argument(
        '--config', 
        type=str, 
        default='default',
        choices=['default', 'quick_test', 'full_training'],
        help='Predefined configuration to use'
    )
    
    # Override config parameters
    parser.add_argument('--batch-size', type=int, default=None, help='Batch size')
    parser.add_argument('--num-epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--learning-rate', type=float, default=None, help='Learning rate')
    parser.add_argument('--temperature', type=float, default=None, help='Temperature for loss')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--checkpoint-dir', type=str, default=None, help='Checkpoint directory')
    parser.add_argument('--data-root', type=str, default=None, help='Data root directory')
    
    # Resume training
    parser.add_argument(
        '--resume', 
        type=str, 
        default=None,
        help='Path to checkpoint to resume from'
    )
    
    return parser.parse_args()


def get_config_from_args(args):
    """
    Get configuration based on command line arguments.
    
    Args:
        args: Parsed command line arguments
    
    Returns:
        config: TrainingConfig object
    """
    # Select base configuration
    if args.config == 'quick_test':
        config = get_quick_test_config()
    elif args.config == 'full_training':
        config = get_full_training_config()
    else:
        config = TrainingConfig()
    
    # Override with command line arguments
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.num_epochs is not None:
        config.num_epochs = args.num_epochs
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
    if args.temperature is not None:
        config.temperature = args.temperature
    if args.seed is not None:
        config.seed = args.seed
    if args.checkpoint_dir is not None:
        config.checkpoint_dir = args.checkpoint_dir
    if args.data_root is not None:
        config.data_root = args.data_root
    
    return config


def main():
    """
    Main training function.
    """
    # Parse arguments
    args = parse_args()
    
    # Get configuration
    config = get_config_from_args(args)
    
    # Print configuration
    config.print_config()
    
    # Set random seed for reproducibility
    set_seed(config.seed)
    
    # Print device information
    print_device_info()
    
    # Create checkpoint directory
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    
    # Save configuration
    save_config(config, config.checkpoint_dir)
    
    print("\n" + "=" * 60)
    print("Loading Data...")
    print("=" * 60)
    
    # Create dataloaders
    train_loader, test_loader = get_stl10_dataloaders(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        root=config.data_root
    )
    
    print(f"Training batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    print(f"Total training samples: {len(train_loader.dataset)}")
    
    print("\n" + "=" * 60)
    print("Creating Model...")
    print("=" * 60)
    
    # Create model
    model = get_model(
        projection_dim=config.projection_dim,
        hidden_dim=config.hidden_dim,
        device=config.device
    )
    
    # Count parameters
    total_params, trainable_params = count_parameters(model)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\n" + "=" * 60)
    print("Setting up Training...")
    print("=" * 60)
    
    # Create loss function
    criterion = get_loss_function(
        loss_type=config.loss_type,
        temperature=config.temperature,
        device=config.device
    )
    
    # Create optimizer
    optimizer = create_optimizer(
        model,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    # Create scheduler
    scheduler = None
    if config.use_scheduler:
        scheduler = create_scheduler(
            optimizer,
            num_epochs=config.num_epochs,
            eta_min=config.eta_min
        )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=config.device,
        log_interval=config.log_interval
    )
    
    # Resume from checkpoint if specified
    if args.resume is not None:
        from utils import load_checkpoint
        state_dict = load_checkpoint(args.resume, model, optimizer, scheduler)
        trainer.current_epoch = state_dict['epoch']
        trainer.global_step = state_dict['global_step']
        trainer.train_losses = state_dict['train_losses']
        print(f"Resumed from epoch {trainer.current_epoch}")
    
    print("\n" + "=" * 60)
    print("Starting Training...")
    print("=" * 60)
    
    # Train the model
    try:
        for epoch in range(trainer.current_epoch, config.num_epochs):
            # Train one epoch
            avg_loss = trainer.train_epoch()
            trainer.train_losses.append(avg_loss)
            trainer.current_epoch = epoch + 1
            
            # Update scheduler
            if scheduler is not None:
                scheduler.step()
            
            # Save checkpoint
            if (epoch + 1) % config.save_interval == 0:
                checkpoint_filename = f'checkpoint_epoch_{epoch + 1}.pth'
                save_checkpoint(
                    trainer.get_state_dict(),
                    config.checkpoint_dir,
                    filename=checkpoint_filename
                )
            
            # Plot training curves
            plot_path = os.path.join(config.checkpoint_dir, 'training_curve.png')
            plot_training_curves(trainer.train_losses, save_path=plot_path)
        
        print("\n" + "=" * 60)
        print("Training Completed Successfully!")
        print("=" * 60)
        
        # Save final model
        final_checkpoint = os.path.join(config.checkpoint_dir, 'final_model.pth')
        save_checkpoint(
            trainer.get_state_dict(),
            config.checkpoint_dir,
            filename='final_model.pth',
            is_best=True
        )
        
        print(f"\nFinal model saved to {final_checkpoint}")
        print(f"Training curves saved to {os.path.join(config.checkpoint_dir, 'training_curve.png')}")
        print(f"Configuration saved to {os.path.join(config.checkpoint_dir, 'config.json')}")
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user!")
        
        # Save checkpoint on interruption
        interrupted_checkpoint = os.path.join(config.checkpoint_dir, 'interrupted_checkpoint.pth')
        save_checkpoint(
            trainer.get_state_dict(),
            config.checkpoint_dir,
            filename='interrupted_checkpoint.pth'
        )
        print(f"Checkpoint saved to {interrupted_checkpoint}")
        print("You can resume training using: python main.py --resume interrupted_checkpoint.pth")
    
    except Exception as e:
        print(f"\n\nError during training: {str(e)}")
        import traceback
        traceback.print_exc()
        
        # Save checkpoint on error
        error_checkpoint = os.path.join(config.checkpoint_dir, 'error_checkpoint.pth')
        save_checkpoint(
            trainer.get_state_dict(),
            config.checkpoint_dir,
            filename='error_checkpoint.pth'
        )
        print(f"Checkpoint saved to {error_checkpoint}")


if __name__ == '__main__':
    main()
