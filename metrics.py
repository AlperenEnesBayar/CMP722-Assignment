"""
Metrics module for evaluation and comparison.
Includes accuracy, precision, recall, F1-score, and confusion matrix.
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import os


class MetricsCalculator:
    """
    Calculate and store classification metrics.
    """
    
    def __init__(self, num_classes=10, class_names=None):
        """
        Args:
            num_classes: Number of classes
            class_names: List of class names
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class {i}" for i in range(num_classes)]
        self.reset()
    
    def reset(self):
        """Reset all stored predictions and labels."""
        self.all_predictions = []
        self.all_labels = []
    
    def update(self, predictions, labels):
        """
        Update with new predictions and labels.
        
        Args:
            predictions: Predicted labels (batch_size,)
            labels: Ground truth labels (batch_size,)
        """
        if torch.is_tensor(predictions):
            predictions = predictions.cpu().numpy()
        if torch.is_tensor(labels):
            labels = labels.cpu().numpy()
        
        self.all_predictions.extend(predictions)
        self.all_labels.extend(labels)
    
    def compute(self):
        """
        Compute all metrics.
        
        Returns:
            metrics_dict: Dictionary containing all metrics
        """
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_predictions)
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        }
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        metrics['per_class'] = {
            'precision': precision_per_class,
            'recall': recall_per_class,
            'f1': f1_per_class
        }
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        return metrics
    
    def get_classification_report(self):
        """
        Get sklearn classification report.
        
        Returns:
            report: String containing the classification report
        """
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_predictions)
        
        return classification_report(
            y_true, 
            y_pred, 
            target_names=self.class_names,
            zero_division=0
        )
    
    def plot_confusion_matrix(self, save_path=None, title='Confusion Matrix'):
        """
        Plot confusion matrix as a heatmap.
        
        Args:
            save_path: Path to save the plot
            title: Title for the plot
        """
        metrics = self.compute()
        cm = metrics['confusion_matrix']
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count'}
        )
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        plt.close()


def evaluate_model(model, dataloader, device='cuda', num_classes=10, class_names=None):
    """
    Evaluate a model on a dataset and compute metrics.
    
    Args:
        model: Model to evaluate
        dataloader: DataLoader for evaluation
        device: Device to run evaluation on
        num_classes: Number of classes
        class_names: List of class names
    
    Returns:
        metrics: Dictionary containing all metrics
        metrics_calculator: MetricsCalculator object with stored predictions
    """
    model.eval()
    metrics_calculator = MetricsCalculator(num_classes=num_classes, class_names=class_names)
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            _, predictions = torch.max(outputs, 1)
            
            # Update metrics
            metrics_calculator.update(predictions, labels)
    
    # Compute metrics
    metrics = metrics_calculator.compute()
    
    return metrics, metrics_calculator


def print_metrics(metrics, model_name='Model'):
    """
    Print metrics in a formatted way.
    
    Args:
        metrics: Dictionary containing metrics
        model_name: Name of the model
    """
    print("=" * 60)
    print(f"{model_name} - Evaluation Metrics")
    print("=" * 60)
    print(f"Accuracy:           {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Precision (macro):  {metrics['precision_macro']:.4f}")
    print(f"Precision (weighted): {metrics['precision_weighted']:.4f}")
    print(f"Recall (macro):     {metrics['recall_macro']:.4f}")
    print(f"Recall (weighted):  {metrics['recall_weighted']:.4f}")
    print(f"F1-Score (macro):   {metrics['f1_macro']:.4f}")
    print(f"F1-Score (weighted): {metrics['f1_weighted']:.4f}")
    print("=" * 60)


def compare_models(metrics1, metrics2, name1='Model 1', name2='Model 2'):
    """
    Compare two models' metrics side by side.
    
    Args:
        metrics1: Metrics dictionary for first model
        metrics2: Metrics dictionary for second model
        name1: Name of first model
        name2: Name of second model
    """
    print("\n" + "=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)
    print(f"{'Metric':<25} {name1:<25} {name2:<25}")
    print("-" * 80)
    
    metric_names = [
        ('Accuracy', 'accuracy'),
        ('Precision (macro)', 'precision_macro'),
        ('Precision (weighted)', 'precision_weighted'),
        ('Recall (macro)', 'recall_macro'),
        ('Recall (weighted)', 'recall_weighted'),
        ('F1-Score (macro)', 'f1_macro'),
        ('F1-Score (weighted)', 'f1_weighted'),
    ]
    
    for display_name, key in metric_names:
        val1 = metrics1[key]
        val2 = metrics2[key]
        diff = val2 - val1
        
        # Add indicator for which is better
        if diff > 0:
            indicator = f"(+{diff:.4f}) ✓"
        elif diff < 0:
            indicator = f"({diff:.4f})"
        else:
            indicator = "(same)"
        
        print(f"{display_name:<25} {val1:.4f} ({val1*100:.2f}%){'':<8} {val2:.4f} ({val2*100:.2f}%) {indicator}")
    
    print("=" * 80)
    
    # Calculate improvement percentage
    acc_improvement = ((metrics2['accuracy'] - metrics1['accuracy']) / metrics1['accuracy']) * 100
    print(f"\nAccuracy Improvement: {acc_improvement:+.2f}%")
    
    if acc_improvement > 0:
        print(f"✓ {name2} performs better by {acc_improvement:.2f}%")
    elif acc_improvement < 0:
        print(f"✗ {name2} performs worse by {abs(acc_improvement):.2f}%")
    else:
        print("Both models perform equally")
    print("=" * 80)


def save_metrics_to_file(metrics, filepath, model_name='Model'):
    """
    Save metrics to a text file.
    
    Args:
        metrics: Dictionary containing metrics
        filepath: Path to save the file
        model_name: Name of the model
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write(f"{model_name} - Evaluation Metrics\n")
        f.write("=" * 60 + "\n")
        f.write(f"Accuracy:           {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)\n")
        f.write(f"Precision (macro):  {metrics['precision_macro']:.4f}\n")
        f.write(f"Precision (weighted): {metrics['precision_weighted']:.4f}\n")
        f.write(f"Recall (macro):     {metrics['recall_macro']:.4f}\n")
        f.write(f"Recall (weighted):  {metrics['recall_weighted']:.4f}\n")
        f.write(f"F1-Score (macro):   {metrics['f1_macro']:.4f}\n")
        f.write(f"F1-Score (weighted): {metrics['f1_weighted']:.4f}\n")
        f.write("=" * 60 + "\n")
    
    print(f"Metrics saved to {filepath}")


if __name__ == '__main__':
    # Test metrics calculator
    num_classes = 10
    num_samples = 100
    
    # Generate dummy predictions and labels
    y_true = np.random.randint(0, num_classes, num_samples)
    y_pred = np.random.randint(0, num_classes, num_samples)
    
    # Calculate metrics
    calculator = MetricsCalculator(num_classes=num_classes)
    calculator.update(y_pred, y_true)
    
    metrics = calculator.compute()
    print_metrics(metrics, model_name='Test Model')
    
    print("\nClassification Report:")
    print(calculator.get_classification_report())
