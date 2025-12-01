"""
Fine-tuning and comparison script.
Trains both pretrained model and baseline ResNet34, then compares results.
"""

import torch
import torch.nn as nn
import argparse
import os
from pathlib import Path

from model import SimCLRResNet34
from finetune_dataloader import get_finetune_dataloaders, STL10_CLASSES
from finetune_train import (
    SupervisedTrainer,
    create_supervised_optimizer,
    create_supervised_scheduler,
    plot_training_history
)
from metrics import (
    evaluate_model,
    print_metrics,
    compare_models,
    save_metrics_to_file
)
from utils import set_seed, print_device_info
from torchvision.models import resnet34


class PretrainedClassifier(nn.Module):
    """
    Classifier using pretrained SimCLR encoder.
    """
    
    def __init__(self, pretrained_encoder, num_classes=10, freeze_encoder=False):
        """
        Args:
            pretrained_encoder: Pretrained ResNet34 encoder
            num_classes: Number of output classes
            freeze_encoder: Whether to freeze encoder weights
        """
        super(PretrainedClassifier, self).__init__()
        self.encoder = pretrained_encoder
        
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        
        # Linear classifier (ResNet34 outputs 512-dim features)
        self.classifier = nn.Linear(512, num_classes)
    
    def forward(self, x):
        features = self.encoder(x)
        logits = self.classifier(features)
        return logits


class BaselineClassifier(nn.Module):
    """
    Baseline ResNet34 classifier trained from scratch.
    """
    
    def __init__(self, num_classes=10):
        """
        Args:
            num_classes: Number of output classes
        """
        super(BaselineClassifier, self).__init__()
        self.model = resnet34(weights=None)
        
        # Replace final layer with classifier for num_classes
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, num_classes)
    
    def forward(self, x):
        return self.model(x)


def load_pretrained_encoder(checkpoint_path, device='cuda'):
    """
    Load pretrained encoder from SimCLR checkpoint.
    
    Args:
        checkpoint_path: Path to the pretrained checkpoint
        device: Device to load the model on
    
    Returns:
        encoder: Pretrained encoder (without projection head)
    """
    print(f"Loading pretrained encoder from {checkpoint_path}")
    
    # Create SimCLR model
    simclr_model = SimCLRResNet34(projection_dim=128, hidden_dim=512)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    simclr_model.load_state_dict(checkpoint['model_state_dict'])
    
    # Extract encoder (without projection head)
    encoder = simclr_model.get_encoder()
    encoder = encoder.to(device)
    
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    return encoder


def parse_args():
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser(
        description='Fine-tune pretrained model and compare with baseline'
    )
    
    parser.add_argument(
        '--pretrained-checkpoint',
        type=str,
        default='checkpoints/final_model.pth',
        help='Path to pretrained SimCLR checkpoint'
    )
    parser.add_argument(
        '--freeze-encoder',
        action='store_true',
        help='Freeze encoder weights (linear evaluation only)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=64,
        help='Batch size for training'
    )
    parser.add_argument(
        '--num-epochs',
        type=int,
        default=10,
        help='Number of epochs to train'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=1e-3,
        help='Learning rate'
    )
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=1e-4,
        help='Weight decay'
    )
    parser.add_argument(
        '--num-workers',
        type=int,
        default=4,
        help='Number of data loading workers'
    )
    parser.add_argument(
        '--data-root',
        type=str,
        default='./data',
        help='Root directory for dataset'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./finetune_results',
        help='Directory to save results'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    parser.add_argument(
        '--skip-baseline',
        action='store_true',
        help='Skip training baseline model'
    )
    
    return parser.parse_args()


def main():
    """
    Main function for fine-tuning and comparison.
    """
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Print device info
    print_device_info()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Determine device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("\n" + "="*80)
    print("FINE-TUNING AND COMPARISON EXPERIMENT")
    print("="*80)
    print(f"Configuration:")
    print(f"  Pretrained checkpoint: {args.pretrained_checkpoint}")
    print(f"  Freeze encoder: {args.freeze_encoder}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Number of epochs: {args.num_epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Weight decay: {args.weight_decay}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Device: {device}")
    print("="*80)
    
    # Load data
    print("\nLoading STL-10 labeled dataset...")
    train_loader, test_loader, num_classes = get_finetune_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        root=args.data_root
    )
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Number of classes: {num_classes}")
    
    # Define loss function
    criterion = nn.CrossEntropyLoss()
    
    # ========================================================================
    # 1. TRAIN PRETRAINED MODEL
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 1: Fine-tuning Pretrained Model (SimCLR + Fine-tune)")
    print("="*80)
    
    # Load pretrained encoder
    pretrained_encoder = load_pretrained_encoder(args.pretrained_checkpoint, device)
    
    # Create classifier with pretrained encoder
    pretrained_model = PretrainedClassifier(
        pretrained_encoder,
        num_classes=num_classes,
        freeze_encoder=args.freeze_encoder
    )
    pretrained_model = pretrained_model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in pretrained_model.parameters())
    trainable_params = sum(p.numel() for p in pretrained_model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create optimizer and scheduler
    pretrained_optimizer = create_supervised_optimizer(
        pretrained_model,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay
    )
    pretrained_scheduler = create_supervised_scheduler(
        pretrained_optimizer,
        num_epochs=args.num_epochs
    )
    
    # Create trainer
    pretrained_trainer = SupervisedTrainer(
        model=pretrained_model,
        train_loader=train_loader,
        test_loader=test_loader,
        optimizer=pretrained_optimizer,
        criterion=criterion,
        scheduler=pretrained_scheduler,
        device=device,
        model_name='Pretrained Model'
    )
    
    # Train
    pretrained_history = pretrained_trainer.train(num_epochs=args.num_epochs)
    
    # Save training plot
    plot_training_history(
        pretrained_history,
        save_path=os.path.join(args.output_dir, 'pretrained_training_history.png'),
        model_name='Pretrained Model'
    )
    
    # Evaluate and compute metrics
    print("\nEvaluating pretrained model...")
    pretrained_metrics, pretrained_calculator = evaluate_model(
        pretrained_model,
        test_loader,
        device=device,
        num_classes=num_classes,
        class_names=STL10_CLASSES
    )
    
    print_metrics(pretrained_metrics, model_name='Pretrained Model')
    
    # Save confusion matrix
    pretrained_calculator.plot_confusion_matrix(
        save_path=os.path.join(args.output_dir, 'pretrained_confusion_matrix.png'),
        title='Pretrained Model - Confusion Matrix'
    )
    
    # Save classification report
    with open(os.path.join(args.output_dir, 'pretrained_classification_report.txt'), 'w') as f:
        f.write(pretrained_calculator.get_classification_report())
    
    # Save metrics
    save_metrics_to_file(
        pretrained_metrics,
        os.path.join(args.output_dir, 'pretrained_metrics.txt'),
        model_name='Pretrained Model'
    )
    
    # ========================================================================
    # 2. TRAIN BASELINE MODEL
    # ========================================================================
    if not args.skip_baseline:
        print("\n" + "="*80)
        print("STEP 2: Training Baseline Model (ResNet34 from scratch)")
        print("="*80)
        
        # Create baseline model
        baseline_model = BaselineClassifier(num_classes=num_classes)
        baseline_model = baseline_model.to(device)
        
        # Count parameters
        total_params = sum(p.numel() for p in baseline_model.parameters())
        trainable_params = sum(p.numel() for p in baseline_model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
        # Create optimizer and scheduler
        baseline_optimizer = create_supervised_optimizer(
            baseline_model,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay
        )
        baseline_scheduler = create_supervised_scheduler(
            baseline_optimizer,
            num_epochs=args.num_epochs
        )
        
        # Create trainer
        baseline_trainer = SupervisedTrainer(
            model=baseline_model,
            train_loader=train_loader,
            test_loader=test_loader,
            optimizer=baseline_optimizer,
            criterion=criterion,
            scheduler=baseline_scheduler,
            device=device,
            model_name='Baseline Model'
        )
        
        # Train
        baseline_history = baseline_trainer.train(num_epochs=args.num_epochs)
        
        # Save training plot
        plot_training_history(
            baseline_history,
            save_path=os.path.join(args.output_dir, 'baseline_training_history.png'),
            model_name='Baseline Model'
        )
        
        # Evaluate and compute metrics
        print("\nEvaluating baseline model...")
        baseline_metrics, baseline_calculator = evaluate_model(
            baseline_model,
            test_loader,
            device=device,
            num_classes=num_classes,
            class_names=STL10_CLASSES
        )
        
        print_metrics(baseline_metrics, model_name='Baseline Model')
        
        # Save confusion matrix
        baseline_calculator.plot_confusion_matrix(
            save_path=os.path.join(args.output_dir, 'baseline_confusion_matrix.png'),
            title='Baseline Model - Confusion Matrix'
        )
        
        # Save classification report
        with open(os.path.join(args.output_dir, 'baseline_classification_report.txt'), 'w') as f:
            f.write(baseline_calculator.get_classification_report())
        
        # Save metrics
        save_metrics_to_file(
            baseline_metrics,
            os.path.join(args.output_dir, 'baseline_metrics.txt'),
            model_name='Baseline Model'
        )
        
        # ========================================================================
        # 3. COMPARE MODELS
        # ========================================================================
        print("\n" + "="*80)
        print("STEP 3: Comparing Models")
        print("="*80)
        
        compare_models(
            baseline_metrics,
            pretrained_metrics,
            name1='Baseline (from scratch)',
            name2='Pretrained (SimCLR + fine-tune)'
        )
        
        # Save comparison to file
        with open(os.path.join(args.output_dir, 'comparison_results.txt'), 'w') as f:
            f.write("="*80 + "\n")
            f.write("MODEL COMPARISON\n")
            f.write("="*80 + "\n\n")
            f.write("Baseline Model (ResNet34 from scratch):\n")
            f.write(f"  Test Accuracy: {baseline_metrics['accuracy']:.4f} ({baseline_metrics['accuracy']*100:.2f}%)\n")
            f.write(f"  F1-Score (macro): {baseline_metrics['f1_macro']:.4f}\n\n")
            f.write("Pretrained Model (SimCLR + fine-tune):\n")
            f.write(f"  Test Accuracy: {pretrained_metrics['accuracy']:.4f} ({pretrained_metrics['accuracy']*100:.2f}%)\n")
            f.write(f"  F1-Score (macro): {pretrained_metrics['f1_macro']:.4f}\n\n")
            acc_improvement = ((pretrained_metrics['accuracy'] - baseline_metrics['accuracy']) / baseline_metrics['accuracy']) * 100
            f.write(f"Improvement: {acc_improvement:+.2f}%\n")
        
        print(f"\nAll results saved to: {args.output_dir}/")
    
    else:
        print("\nSkipping baseline model training (--skip-baseline flag set)")
        print(f"\nPretrained model results saved to: {args.output_dir}/")
    
    # Save final summary
    print("\n" + "="*80)
    print("EXPERIMENT COMPLETED")
    print("="*80)
    print(f"Results saved to: {args.output_dir}/")
    print("\nGenerated files:")
    print(f"  - pretrained_training_history.png")
    print(f"  - pretrained_confusion_matrix.png")
    print(f"  - pretrained_classification_report.txt")
    print(f"  - pretrained_metrics.txt")
    if not args.skip_baseline:
        print(f"  - baseline_training_history.png")
        print(f"  - baseline_confusion_matrix.png")
        print(f"  - baseline_classification_report.txt")
        print(f"  - baseline_metrics.txt")
        print(f"  - comparison_results.txt")
    print("="*80)


if __name__ == '__main__':
    main()
