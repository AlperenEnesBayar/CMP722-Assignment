# Project Summary: Unsupervised Learning + Fine-tuning on STL-10

## Complete Project Structure

```
/home/alperen/Projects/School/
│
├── README.md                        # Main documentation for unsupervised training
├── FINETUNE_README.md              # Documentation for fine-tuning experiment
├── requirements.txt                 # Python dependencies
│
├── Unsupervised Training (SimCLR)
│   ├── main.py                     # Main entry point for unsupervised training
│   ├── config.py                   # Configuration and hyperparameters
│   ├── dataloader.py               # STL-10 unlabeled data with augmentations
│   ├── model.py                    # ResNet34 + projection head
│   ├── loss.py                     # NT-Xent contrastive loss
│   ├── train.py                    # Unsupervised training loop
│   └── utils.py                    # Helper functions
│
└── Fine-tuning & Comparison
    ├── finetune_main.py            # Main script for fine-tuning experiment
    ├── finetune_dataloader.py      # STL-10 labeled data loader
    ├── finetune_train.py           # Supervised training loop
    └── metrics.py                  # Evaluation metrics and comparison
```

## Quick Start Guide

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Unsupervised Pretraining (Optional - if you don't have checkpoints/final_model.pth)
```bash
# Quick test (2 epochs)
python main.py --config quick_test

# OR full training (100 epochs - takes several hours)
python main.py --num-epochs 100
```

### Step 3: Fine-tuning and Comparison (YOUR MAIN TASK)
```bash
# Run complete experiment: pretrained vs baseline, 10 epochs each
python finetune_main.py --num-epochs 10
```

This will:
- ✅ Load pretrained encoder from `checkpoints/final_model.pth`
- ✅ Fine-tune on STL-10's 5,000 labeled images (10 epochs)
- ✅ Train baseline ResNet34 from scratch (10 epochs)
- ✅ Generate comprehensive metrics (accuracy, precision, recall, F1)
- ✅ Create confusion matrices for both models
- ✅ Compare results side-by-side
- ✅ Save everything to `finetune_results/`

## Expected Output

After running the fine-tuning experiment, you'll get:

### Console Output
```
==================================================
MODEL COMPARISON
==================================================
Metric                    Baseline            Pretrained
--------------------------------------------------
Accuracy                  45.23%              67.89% ✓
Precision (macro)         43.12%              66.54% ✓
Recall (macro)            44.56%              67.12% ✓
F1-Score (macro)          43.21%              66.78% ✓
==================================================

Accuracy Improvement: +50.15%
✓ Pretrained performs better by 50.15%
```

### Generated Files in `finetune_results/`
1. **Training curves** (PNG files showing loss/accuracy over epochs)
2. **Confusion matrices** (heatmaps for both models)
3. **Classification reports** (per-class metrics)
4. **Comparison summary** (side-by-side results)

## Key Features

### Unsupervised Training
- 🎯 SimCLR framework with contrastive learning
- 🔄 Two augmented views per image
- 📊 NT-Xent loss for representation learning
- 💾 Automatic checkpointing and resuming
- 📈 Training curve visualization

### Fine-tuning Experiment
- 🔀 Transfer learning from pretrained encoder
- 📊 Comprehensive metrics (accuracy, precision, recall, F1)
- 🎨 Confusion matrix visualization
- ⚖️ Side-by-side comparison with baseline
- 📝 Detailed classification reports

## Configuration Options

### Fine-tuning
```bash
# Basic usage
python finetune_main.py --num-epochs 10

# Custom checkpoint
python finetune_main.py --pretrained-checkpoint path/to/checkpoint.pth

# Linear evaluation (freeze encoder)
python finetune_main.py --freeze-encoder --num-epochs 10

# Custom learning rate
python finetune_main.py --learning-rate 5e-4 --num-epochs 10

# Skip baseline
python finetune_main.py --skip-baseline --num-epochs 10
```

## Dataset Information

**STL-10 Dataset**:
- **Unlabeled**: 100,000 images (96×96) - used for unsupervised pretraining
- **Labeled Train**: 5,000 images - used for fine-tuning
- **Test**: 8,000 images - used for evaluation
- **Classes**: 10 (airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck)

## Expected Results

Based on typical performance:

| Model | Expected Accuracy |
|-------|------------------|
| **Baseline (from scratch)** | 40-50% |
| **Pretrained (SimCLR + fine-tune)** | 60-75% |
| **Improvement** | +15-30% absolute |

This demonstrates the power of unsupervised pretraining for transfer learning!

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
tqdm>=4.65.0
matplotlib>=3.7.0
numpy>=1.24.0
scikit-learn>=1.3.0
seaborn>=0.12.0
```

## Troubleshooting

**No checkpoint found?**
- Run unsupervised training first: `python main.py --config quick_test`

**Out of memory?**
- Reduce batch size: `python finetune_main.py --batch-size 32`

**Low accuracy?**
- Ensure pretrained model was trained sufficiently
- Try different learning rates: `--learning-rate 1e-4` or `--learning-rate 5e-4`

## Notes

- GPU recommended (8GB+ VRAM for default batch size)
- Training baseline + pretrained takes ~30-60 minutes with 10 epochs
- All results are saved and can be analyzed later
- Reproducible with `--seed` parameter

---

**Ready to run!** Start with: `python finetune_main.py --num-epochs 10`
