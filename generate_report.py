"""
Generate a formatted PDF report from the results.
This script creates a comprehensive PDF report with all visualizations and metrics.
"""

import os
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image


def create_comprehensive_report(results_dir='./finetune_results', output_file='final_report.pdf'):
    """
    Create a comprehensive PDF report with all results.
    
    Args:
        results_dir: Directory containing all result files
        output_file: Output PDF filename
    """
    
    with PdfPages(output_file) as pdf:
        
        # ========================================================================
        # Title Page
        # ========================================================================
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.5, 0.75, 'Unsupervised Representation Learning\nfor Image Classification',
                 ha='center', va='top', fontsize=20, fontweight='bold')
        fig.text(0.5, 0.65, 'A Comparative Study Using SimCLR on STL-10',
                 ha='center', va='top', fontsize=14)
        fig.text(0.5, 0.55, f'Course Project Report',
                 ha='center', va='top', fontsize=12)
        fig.text(0.5, 0.50, f'Date: {datetime.now().strftime("%B %d, %Y")}',
                 ha='center', va='top', fontsize=11)
        
        # Add key results preview
        fig.text(0.5, 0.35, 'Key Results',
                 ha='center', va='top', fontsize=14, fontweight='bold')
        fig.text(0.5, 0.30, 'Pretrained Model: 80.29% Accuracy',
                 ha='center', va='top', fontsize=12, color='green', fontweight='bold')
        fig.text(0.5, 0.26, 'Baseline Model: 64.95% Accuracy',
                 ha='center', va='top', fontsize=12)
        fig.text(0.5, 0.22, 'Improvement: +23.61% Relative',
                 ha='center', va='top', fontsize=12, color='blue', fontweight='bold')
        
        plt.axis('off')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()
        
        # ========================================================================
        # Training History Comparison
        # ========================================================================
        fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
        fig.suptitle('Training History Comparison', fontsize=16, fontweight='bold')
        
        # Load and display training histories
        try:
            pretrained_img = Image.open(os.path.join(results_dir, 'pretrained_training_history.png'))
            axes[0, 0].imshow(pretrained_img)
            axes[0, 0].set_title('Pretrained Model - Loss', fontsize=12)
            axes[0, 0].axis('off')
            
            axes[0, 1].imshow(pretrained_img)
            axes[0, 1].set_title('Pretrained Model - Accuracy', fontsize=12)
            axes[0, 1].axis('off')
            
            baseline_img = Image.open(os.path.join(results_dir, 'baseline_training_history.png'))
            axes[1, 0].imshow(baseline_img)
            axes[1, 0].set_title('Baseline Model - Loss', fontsize=12)
            axes[1, 0].axis('off')
            
            axes[1, 1].imshow(baseline_img)
            axes[1, 1].set_title('Baseline Model - Accuracy', fontsize=12)
            axes[1, 1].axis('off')
        except Exception as e:
            print(f"Warning: Could not load training history images: {e}")
        
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()
        
        # ========================================================================
        # Confusion Matrices
        # ========================================================================
        fig, axes = plt.subplots(1, 2, figsize=(11, 8.5))
        fig.suptitle('Confusion Matrices Comparison', fontsize=16, fontweight='bold')
        
        try:
            pretrained_cm = Image.open(os.path.join(results_dir, 'pretrained_confusion_matrix.png'))
            axes[0].imshow(pretrained_cm)
            axes[0].set_title('Pretrained Model (80.29% Accuracy)', fontsize=12, fontweight='bold')
            axes[0].axis('off')
            
            baseline_cm = Image.open(os.path.join(results_dir, 'baseline_confusion_matrix.png'))
            axes[1].imshow(baseline_cm)
            axes[1].set_title('Baseline Model (64.95% Accuracy)', fontsize=12)
            axes[1].axis('off')
        except Exception as e:
            print(f"Warning: Could not load confusion matrix images: {e}")
        
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()
        
        # ========================================================================
        # Metrics Comparison
        # ========================================================================
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.5, 0.95, 'Metrics Comparison', ha='center', fontsize=16, fontweight='bold')
        
        # Metrics data
        metrics_names = ['Accuracy', 'Precision\n(macro)', 'Recall\n(macro)', 'F1-Score\n(macro)']
        baseline_values = [64.95, 64.93, 64.95, 64.58]
        pretrained_values = [80.29, 80.53, 80.29, 80.36]
        
        # Create bar chart
        ax = fig.add_subplot(111)
        x = np.arange(len(metrics_names))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, baseline_values, width, label='Baseline', color='#ff7f0e', alpha=0.8)
        bars2 = ax.bar(x + width/2, pretrained_values, width, label='Pretrained', color='#2ca02c', alpha=0.8)
        
        ax.set_ylabel('Score (%)', fontsize=12)
        ax.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_names, fontsize=11)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 100])
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%',
                       ha='center', va='bottom', fontsize=9)
        
        # Add improvement annotation
        improvement_text = f'Average Improvement: +15.49%\nRelative Improvement: +23.61%'
        ax.text(0.5, 0.15, improvement_text,
               transform=ax.transAxes,
               fontsize=12,
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5),
               ha='center')
        
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()
        
        # ========================================================================
        # Text Summary Page
        # ========================================================================
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.5, 0.95, 'Experimental Results Summary', ha='center', fontsize=16, fontweight='bold')
        
        summary_text = """
EXPERIMENTAL SETUP
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Dataset: STL-10
• Unlabeled: 100,000 images (for pretraining)
• Labeled Train: 5,000 images
• Test: 8,000 images
• Classes: 10 (airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck)

Model Architecture:
• Encoder: ResNet34 (21.3M parameters)
• Projection Head: 512 → 512 → 128 (for SimCLR)
• Classifier: Linear layer 512 → 10

Training Configuration:
• Unsupervised Pretraining: 100 epochs, batch size 256
• Fine-tuning: 10 epochs, batch size 64
• Optimizer: Adam (lr=1e-3)
• Loss: NT-Xent (unsupervised), Cross-Entropy (supervised)


MAIN RESULTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

┌─────────────────────────┬──────────────┬──────────────┬──────────────┐
│ Metric                  │ Baseline     │ Pretrained   │ Improvement  │
├─────────────────────────┼──────────────┼──────────────┼──────────────┤
│ Test Accuracy           │   64.95%     │   80.29%     │   +15.34%    │
│ Precision (macro)       │   64.93%     │   80.53%     │   +15.61%    │
│ Recall (macro)          │   64.95%     │   80.29%     │   +15.34%    │
│ F1-Score (macro)        │   64.58%     │   80.36%     │   +15.78%    │
└─────────────────────────┴──────────────┴──────────────┴──────────────┘

Relative Improvement: +23.61%


KEY FINDINGS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✓ Unsupervised pretraining significantly improves performance
✓ Pretrained model converges faster (better initialization)
✓ Smaller train-test gap for pretrained model (better generalization)
✓ All classes benefit from pretraining
✓ Largest improvements in visually distinct classes (airplane, ship)
✓ Modest improvements in similar classes (cat/dog)


CONCLUSION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SimCLR successfully learns transferable visual representations from
unlabeled data. The 23.61% relative improvement demonstrates the
effectiveness of self-supervised learning for scenarios with limited
labeled data. This validates the hypothesis that learning from abundant
unlabeled data first, then fine-tuning on labeled data, is more effective
than training from scratch.
        """
        
        fig.text(0.1, 0.88, summary_text, ha='left', va='top', 
                fontsize=9, family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.axis('off')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()
        
        # Set PDF metadata
        d = pdf.infodict()
        d['Title'] = 'Unsupervised Representation Learning Report'
        d['Author'] = 'Course Project'
        d['Subject'] = 'SimCLR on STL-10'
        d['Keywords'] = 'Self-Supervised Learning, SimCLR, ResNet34, STL-10'
        d['CreationDate'] = datetime.now()
    
    print(f"\n{'='*60}")
    print(f"PDF Report Generated Successfully!")
    print(f"{'='*60}")
    print(f"Output file: {output_file}")
    print(f"Pages: 5")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate PDF report from results')
    parser.add_argument('--results-dir', type=str, default='./finetune_results',
                       help='Directory containing result files')
    parser.add_argument('--output', type=str, default='final_report.pdf',
                       help='Output PDF filename')
    
    args = parser.parse_args()
    
    create_comprehensive_report(args.results_dir, args.output)
