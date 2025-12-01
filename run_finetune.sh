#!/bin/bash
# Quick Start Script for Fine-tuning Experiment
# Run this to execute the complete fine-tuning and comparison

echo "=========================================="
echo "STL-10 Fine-tuning Experiment"
echo "=========================================="
echo ""
echo "This will:"
echo "  1. Load pretrained model from checkpoints/final_model.pth"
echo "  2. Fine-tune on labeled data (10 epochs)"
echo "  3. Train baseline from scratch (10 epochs)"
echo "  4. Generate metrics and comparisons"
echo ""
echo "=========================================="
echo ""

# Check if checkpoint exists
if [ ! -f "checkpoints/final_model.pth" ]; then
    echo "⚠️  Warning: checkpoints/final_model.pth not found!"
    echo ""
    echo "You need to run unsupervised pretraining first:"
    echo "  python main.py --config quick_test  # Quick test (2 epochs)"
    echo "  OR"
    echo "  python main.py --num-epochs 100     # Full training"
    echo ""
    read -p "Do you want to run quick test pretraining now? (y/n) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Running quick test pretraining..."
        python main.py --config quick_test
        echo ""
    else
        echo "Exiting. Please run pretraining first."
        exit 1
    fi
fi

echo "Starting fine-tuning experiment..."
echo ""

# Run fine-tuning experiment
python finetune_main.py --num-epochs 10 --batch-size 64 --learning-rate 1e-3

echo ""
echo "=========================================="
echo "Experiment Complete!"
echo "=========================================="
echo ""
echo "Results saved to: finetune_results/"
echo ""
echo "View results:"
echo "  - Training curves: finetune_results/*_training_history.png"
echo "  - Confusion matrices: finetune_results/*_confusion_matrix.png"
echo "  - Metrics: finetune_results/*_metrics.txt"
echo "  - Comparison: finetune_results/comparison_results.txt"
echo ""
echo "=========================================="
