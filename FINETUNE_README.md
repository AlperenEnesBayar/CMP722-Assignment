# Fine-tuning Experiment: Pretrained vs Baseline Comparison

This experiment fine-tunes the pretrained SimCLR ResNet34 model on STL-10's labeled data and compares it against a baseline ResNet34 trained from scratch.

## 📁 New Files for Fine-tuning

```
.
├── finetune_main.py        # Main script for fine-tuning experiment
├── finetune_dataloader.py  # STL-10 labeled dataset loader
├── finetune_train.py       # Supervised training loop
├── metrics.py              # Evaluation metrics and comparison
└── FINETUNE_README.md      # This file
```

## 🎯 Experiment Overview

This experiment compares two approaches:

1. **Pretrained Model (Transfer Learning)**
   - Load encoder pretrained with SimCLR on 100K unlabeled images
   - Add a linear classifier on top
   - Fine-tune on 5,000 labeled images

2. **Baseline Model (From Scratch)**
   - Initialize ResNet34 with random weights
   - Train directly on 5,000 labeled images

Both models are trained for **10 epochs** and evaluated on the same test set (8,000 images).

## 🚀 Quick Start

### Run the Complete Experiment

```bash
# Run both pretrained and baseline models
python finetune_main.py --num-epochs 10
```

This will:
1. Load the pretrained model from `checkpoints/final_model.pth`
2. Fine-tune it on labeled data (10 epochs)
3. Train a baseline ResNet34 from scratch (10 epochs)
4. Generate comprehensive metrics and comparisons
5. Save all results to `finetune_results/`

### Custom Pretrained Checkpoint

If your checkpoint is in a different location:

```bash
python finetune_main.py --pretrained-checkpoint path/to/your/checkpoint.pth --num-epochs 10
```

### Linear Evaluation (Freeze Encoder)

To freeze the encoder and only train the classifier:

```bash
python finetune_main.py --freeze-encoder --num-epochs 10
```

### Skip Baseline Training

If you only want to evaluate the pretrained model:

```bash
python finetune_main.py --skip-baseline --num-epochs 10
```

## 🔧 Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--pretrained-checkpoint` | `checkpoints/final_model.pth` | Path to pretrained model |
| `--freeze-encoder` | False | Freeze encoder (linear eval only) |
| `--batch-size` | 64 | Batch size for training |
| `--num-epochs` | 10 | Number of training epochs |
| `--learning-rate` | 1e-3 | Learning rate |
| `--weight-decay` | 1e-4 | Weight decay |
| `--num-workers` | 4 | Number of data loading workers |
| `--data-root` | `./data` | Dataset root directory |
| `--output-dir` | `./finetune_results` | Results output directory |
| `--seed` | 42 | Random seed |
| `--skip-baseline` | False | Skip baseline training |

## 📊 Generated Results

After running the experiment, you'll find these files in `finetune_results/`:

### Training Curves
- `pretrained_training_history.png` - Loss and accuracy curves for pretrained model
- `baseline_training_history.png` - Loss and accuracy curves for baseline model

### Confusion Matrices
- `pretrained_confusion_matrix.png` - Confusion matrix for pretrained model
- `baseline_confusion_matrix.png` - Confusion matrix for baseline model

### Metrics Reports
- `pretrained_metrics.txt` - Accuracy, precision, recall, F1-score for pretrained
- `baseline_metrics.txt` - Accuracy, precision, recall, F1-score for baseline
- `pretrained_classification_report.txt` - Detailed per-class metrics for pretrained
- `baseline_classification_report.txt` - Detailed per-class metrics for baseline

### Comparison
- `comparison_results.txt` - Side-by-side comparison of both models

## 📈 Expected Results

Based on similar experiments, you should expect:

- **Baseline Model**: ~40-50% accuracy (trained from scratch on limited data)
- **Pretrained Model**: ~60-75% accuracy (benefits from unsupervised pretraining)

The pretrained model typically shows **15-30% improvement** over the baseline, demonstrating the effectiveness of unsupervised pretraining.

## 💡 Example Usage Scenarios

### 1. Quick Test (2 epochs)

```bash
python finetune_main.py --num-epochs 2 --batch-size 32
```

### 2. Full Experiment (10 epochs)

```bash
python finetune_main.py --num-epochs 10 --batch-size 64 --learning-rate 1e-3
```

### 3. Linear Evaluation Only

```bash
python finetune_main.py --freeze-encoder --num-epochs 10
```

### 4. Different Learning Rate for Fine-tuning

```bash
python finetune_main.py --num-epochs 10 --learning-rate 5e-4
```

### 5. Custom Output Directory

```bash
python finetune_main.py --num-epochs 10 --output-dir ./my_results
```

## 🔍 Understanding the Metrics

### Accuracy
- Overall percentage of correct predictions
- Main metric for comparison

### Precision
- Of all predicted positives, how many were actually positive
- Important for minimizing false positives

### Recall
- Of all actual positives, how many were correctly predicted
- Important for minimizing false negatives

### F1-Score
- Harmonic mean of precision and recall
- Balanced metric when classes are imbalanced

### Confusion Matrix
- Shows which classes are confused with each other
- Diagonal elements = correct predictions
- Off-diagonal = misclassifications

## 📝 STL-10 Classes

The dataset contains 10 classes:
1. Airplane
2. Bird
3. Car
4. Cat
5. Deer
6. Dog
7. Horse
8. Monkey
9. Ship
10. Truck

## 🧪 Testing Individual Modules

Test each module independently:

```bash
# Test dataloader
python finetune_dataloader.py

# Test metrics
python metrics.py

# Test training utilities
python finetune_train.py
```

## 📚 Comparison Output Example

```
MODEL COMPARISON
================================================================================
Metric                    Baseline (from scratch)   Pretrained (SimCLR + fine-tune)
--------------------------------------------------------------------------------
Accuracy                  0.4523 (45.23%)           0.6789 (67.89%) (+0.2266) ✓
Precision (macro)         0.4312 (43.12%)           0.6654 (66.54%) (+0.2342) ✓
Recall (macro)            0.4456 (44.56%)           0.6712 (67.12%) (+0.2256) ✓
F1-Score (macro)          0.4321 (43.21%)           0.6678 (66.78%) (+0.2357) ✓
================================================================================

Accuracy Improvement: +50.15%
✓ Pretrained (SimCLR + fine-tune) performs better by 50.15%
```

## 🎓 Key Takeaways

1. **Transfer Learning Works**: Unsupervised pretraining provides strong initialization
2. **Data Efficiency**: Pretrained models need less labeled data to achieve good performance
3. **Feature Quality**: SimCLR learns useful representations without labels
4. **Practical Application**: This approach is valuable when labeled data is scarce

## 🐛 Troubleshooting

**Checkpoint Not Found**:
```bash
# Make sure you've trained the unsupervised model first
python main.py --config quick_test

# Then run fine-tuning
python finetune_main.py
```

**Out of Memory**:
```bash
# Reduce batch size
python finetune_main.py --batch-size 32
```

**Low Accuracy**:
- Ensure pretrained model was trained for sufficient epochs
- Try different learning rates (1e-3, 5e-4, 1e-4)
- Check if encoder is frozen (remove `--freeze-encoder`)

## 📄 Next Steps

After fine-tuning, you can:

1. **Experiment with different hyperparameters**
   - Learning rates
   - Weight decay
   - Number of epochs

2. **Try different fine-tuning strategies**
   - Freeze only early layers
   - Gradual unfreezing
   - Different learning rates for encoder vs classifier

3. **Analyze failure cases**
   - Look at confusion matrix
   - Identify commonly confused classes
   - Visualize misclassified examples

4. **Save and deploy best model**
   - Use for inference on new images
   - Export to ONNX for deployment

## 🤝 Integration with Main Project

This fine-tuning experiment seamlessly integrates with the unsupervised training:

```bash
# Step 1: Unsupervised pretraining (can skip if already done)
python main.py --num-epochs 100

# Step 2: Fine-tuning and comparison
python finetune_main.py --num-epochs 10

# Results are saved in separate directories:
# - checkpoints/           (unsupervised training)
# - finetune_results/      (fine-tuning experiment)
```

---

**Happy Fine-tuning! 🎯**
