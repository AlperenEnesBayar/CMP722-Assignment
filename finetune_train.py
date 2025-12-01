"""
Training loop for supervised fine-tuning and evaluation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import time


class SupervisedTrainer:
    """
    Trainer for supervised classification tasks.
    """
    
    def __init__(
        self,
        model,
        train_loader,
        test_loader,
        optimizer,
        criterion,
        scheduler=None,
        device='cuda',
        model_name='Model'
    ):
        """
        Args:
            model: Model to train
            train_loader: DataLoader for training
            test_loader: DataLoader for testing
            optimizer: Optimizer
            criterion: Loss function (e.g., CrossEntropyLoss)
            scheduler: Learning rate scheduler (optional)
            device: Device to train on
            model_name: Name of the model for logging
        """
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.device = device
        self.model_name = model_name
        
        self.train_losses = []
        self.train_accuracies = []
        self.test_losses = []
        self.test_accuracies = []
        self.current_epoch = 0
    
    def train_epoch(self):
        """
        Train for one epoch.
        
        Returns:
            avg_loss: Average training loss
            avg_acc: Average training accuracy
        """
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        progress_bar = tqdm(
            self.train_loader,
            desc=f"{self.model_name} - Epoch {self.current_epoch + 1} [Train]",
            leave=False
        )
        
        for images, labels in progress_bar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            total_loss += loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_acc = correct / total
        
        return avg_loss, avg_acc
    
    def evaluate(self):
        """
        Evaluate on test set.
        
        Returns:
            avg_loss: Average test loss
            avg_acc: Average test accuracy
        """
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            progress_bar = tqdm(
                self.test_loader,
                desc=f"{self.model_name} - Epoch {self.current_epoch + 1} [Test]",
                leave=False
            )
            
            for images, labels in progress_bar:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Calculate accuracy
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                total_loss += loss.item()
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100 * correct / total:.2f}%'
                })
        
        avg_loss = total_loss / len(self.test_loader)
        avg_acc = correct / total
        
        return avg_loss, avg_acc
    
    def train(self, num_epochs):
        """
        Train for multiple epochs.
        
        Args:
            num_epochs: Number of epochs to train
        
        Returns:
            history: Dictionary containing training history
        """
        print(f"\n{'='*60}")
        print(f"Training {self.model_name}")
        print(f"{'='*60}")
        print(f"Total epochs: {num_epochs}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Test batches: {len(self.test_loader)}")
        print(f"Device: {self.device}")
        print(f"{'='*60}\n")
        
        best_test_acc = 0
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            epoch_start_time = time.time()
            
            # Train one epoch
            train_loss, train_acc = self.train_epoch()
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            
            # Evaluate on test set
            test_loss, test_acc = self.evaluate()
            self.test_losses.append(test_loss)
            self.test_accuracies.append(test_acc)
            
            # Update scheduler
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Track best model
            if test_acc > best_test_acc:
                best_test_acc = test_acc
            
            # Calculate epoch time
            epoch_time = time.time() - epoch_start_time
            
            # Print epoch summary
            print(f"Epoch {epoch + 1}/{num_epochs}:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
            print(f"  Test Loss:  {test_loss:.4f} | Test Acc:  {test_acc*100:.2f}%")
            print(f"  Best Test Acc: {best_test_acc*100:.2f}% | Time: {epoch_time:.2f}s")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            print("-" * 60)
        
        print(f"\nTraining completed!")
        print(f"Best Test Accuracy: {best_test_acc*100:.2f}%")
        print(f"Final Test Accuracy: {test_acc*100:.2f}%")
        print(f"{'='*60}\n")
        
        history = {
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'test_losses': self.test_losses,
            'test_accuracies': self.test_accuracies,
            'best_test_accuracy': best_test_acc,
            'final_test_accuracy': test_acc
        }
        
        return history


def create_supervised_optimizer(model, learning_rate=1e-3, weight_decay=1e-4):
    """
    Create optimizer for supervised training.
    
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


def create_supervised_scheduler(optimizer, num_epochs, eta_min=1e-6):
    """
    Create learning rate scheduler for supervised training.
    
    Args:
        optimizer: Optimizer to schedule
        num_epochs: Total number of training epochs
        eta_min: Minimum learning rate
    
    Returns:
        scheduler: Cosine annealing scheduler
    """
    from torch.optim.lr_scheduler import CosineAnnealingLR
    
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=eta_min
    )
    return scheduler


def plot_training_history(history, save_path=None, model_name='Model'):
    """
    Plot training and test curves.
    
    Args:
        history: Dictionary containing training history
        save_path: Path to save the plot
        model_name: Name of the model
    """
    import matplotlib.pyplot as plt
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    # Plot losses
    ax1.plot(epochs, history['train_losses'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['test_losses'], 'r-', label='Test Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title(f'{model_name} - Loss Curves', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot accuracies
    train_acc = [acc * 100 for acc in history['train_accuracies']]
    test_acc = [acc * 100 for acc in history['test_accuracies']]
    
    ax2.plot(epochs, train_acc, 'b-', label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, test_acc, 'r-', label='Test Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title(f'{model_name} - Accuracy Curves', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is not None:
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
    
    plt.close()


if __name__ == '__main__':
    # Test trainer components
    print("Trainer module loaded successfully!")
    print("Available functions:")
    print("  - SupervisedTrainer: Main training class")
    print("  - create_supervised_optimizer: Create optimizer")
    print("  - create_supervised_scheduler: Create LR scheduler")
    print("  - plot_training_history: Plot training curves")
