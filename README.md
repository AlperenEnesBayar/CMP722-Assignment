# Unsupervised Learning with ResNet34 on STL-10

This project implements unsupervised contrastive learning using **SimCLR** (Simple Framework for Contrastive Learning of Visual Representations) with a **ResNet34** backbone on the **STL-10** dataset.

## 📁 Project Structure

```
.
├── main.py          # Main entry point - orchestrates training
├── config.py        # Configuration management with hyperparameters
├── dataloader.py    # STL-10 dataset loading with augmentations
├── model.py         # ResNet34 with projection head for SimCLR
├── loss.py          # NT-Xent contrastive loss implementation
├── train.py         # Training loop with optimizer and scheduler
├── utils.py         # Helper functions (checkpointing, plotting, etc.)
└── README.md        # This file
```

## 🎯 Features

- **Modular Design**: Each component (data, model, training, etc.) in separate files
- **SimCLR Framework**: Contrastive learning with augmented views
- **ResNet34 Backbone**: Pre-built torchvision model adapted for unsupervised learning
- **Flexible Configuration**: Easy-to-modify hyperparameters
- **Checkpointing**: Save and resume training
- **Progress Tracking**: Loss curves and training metrics

## 📦 Requirements

```bash
pip install torch torchvision tqdm matplotlib
```

Or create a `requirements.txt`:

```
torch>=2.0.0
torchvision>=0.15.0
tqdm>=4.65.0
matplotlib>=3.7.0
```

## 🚀 Quick Start

### Basic Training

```bash
python main.py
```

This will start training with default configuration (100 epochs, batch size 256).

### Quick Test Run

For a quick test with fewer epochs:

```bash
python main.py --config quick_test
```

### Full Training

For full training with recommended hyperparameters:

```bash
python main.py --config full_training
```

### Custom Parameters

Override specific parameters:

```bash
python main.py --batch-size 128 --num-epochs 50 --learning-rate 1e-3
```

### Resume Training

To resume from a checkpoint:

```bash
python main.py --resume checkpoints/checkpoint_epoch_50.pth
```

## 🔧 Configuration Options

Edit `config.py` or use command line arguments:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--batch-size` | 256 | Batch size for training |
| `--num-epochs` | 100 | Number of training epochs |
| `--learning-rate` | 3e-4 | Learning rate |
| `--temperature` | 0.5 | Temperature for contrastive loss |
| `--seed` | 42 | Random seed for reproducibility |
| `--checkpoint-dir` | ./checkpoints | Directory to save checkpoints |
| `--data-root` | ./data | Directory for STL-10 dataset |

## 📊 STL-10 Dataset

The STL-10 dataset contains:
- **Unlabeled**: 100,000 96x96 color images (used for unsupervised training)
- **Train**: 5,000 labeled images (10 classes)
- **Test**: 8,000 labeled images

The dataset will be automatically downloaded on first run.

## 🏗️ Architecture

### Model (`model.py`)
- **Encoder**: ResNet34 (outputs 512-dim features)
- **Projection Head**: 2-layer MLP (512 → 512 → 128)
- Used for contrastive learning during pretraining

### Data Augmentation (`dataloader.py`)
SimCLR-style augmentations:
- Random resized crop (96x96)
- Random horizontal flip
- Color jitter (brightness, contrast, saturation, hue)
- Random grayscale
- Gaussian blur
- Normalization

### Loss Function (`loss.py`)
NT-Xent (Normalized Temperature-scaled Cross Entropy):
- Maximizes agreement between differently augmented views
- Temperature-scaled cosine similarity
- Cross-entropy over positive and negative pairs

## 📈 Training

The training process:

1. **Data Loading**: Two augmented views of each image
2. **Forward Pass**: Both views through encoder + projection head
3. **Loss Computation**: NT-Xent loss between view pairs
4. **Optimization**: Adam optimizer with cosine annealing scheduler
5. **Checkpointing**: Save model every N epochs

### Training Outputs

All outputs are saved in the checkpoint directory:
- `config.json` - Training configuration
- `checkpoint_epoch_N.pth` - Checkpoints every N epochs
- `final_model.pth` - Final trained model
- `best_model.pth` - Best model (if applicable)
- `training_curve.png` - Loss visualization

## 🧪 Testing Individual Modules

Each module can be tested independently:

```bash
# Test dataloader
python dataloader.py

# Test model
python model.py

# Test loss function
python loss.py

# Test config
python config.py

# Test utils
python utils.py
```

## 💡 Usage Examples

### Example 1: Quick Training Test

```bash
python main.py --config quick_test --batch-size 32 --num-epochs 2
```

### Example 2: Large Batch Training

```bash
python main.py --batch-size 512 --num-epochs 200 --learning-rate 4.8e-4
```

### Example 3: Resume Training

```bash
# Start training
python main.py --num-epochs 100

# If interrupted, resume
python main.py --resume checkpoints/interrupted_checkpoint.pth
```

## 📝 Notes

- **GPU Recommended**: Training on CPU will be very slow
- **Memory Requirements**: Batch size 256 requires ~8GB GPU memory
- **Training Time**: ~100 epochs takes several hours on a single GPU
- **Reproducibility**: Set seed for reproducible results

## 🔍 Understanding the Code

### SimCLR Overview

SimCLR learns representations by maximizing agreement between different augmented views of the same image:

1. Take an image and create two augmented versions
2. Pass both through the encoder + projection head
3. Pull together representations of the same image (positive pairs)
4. Push apart representations of different images (negative pairs)

### Key Components

- **`dataloader.py`**: Creates augmented pairs of images
- **`model.py`**: Encoder (ResNet34) + projection head
- **`loss.py`**: Contrastive loss (NT-Xent)
- **`train.py`**: Training loop with backpropagation
- **`main.py`**: Ties everything together

## 🎓 After Pretraining

After unsupervised pretraining, you can:

1. **Fine-tune**: Add a classifier and fine-tune on labeled data
2. **Linear Evaluation**: Freeze encoder, train only linear classifier
3. **Transfer Learning**: Use encoder for downstream tasks

Example for linear evaluation (add to your code):

```python
from model import SimCLRResNet34WithLinearEval

# Load pretrained model
pretrained_model = SimCLRResNet34(projection_dim=128, hidden_dim=512)
checkpoint = torch.load('checkpoints/final_model.pth')
pretrained_model.load_state_dict(checkpoint['model_state_dict'])

# Create linear evaluation model
eval_model = SimCLRResNet34WithLinearEval(
    pretrained_model, 
    num_classes=10, 
    freeze_encoder=True
)
```

## 📚 References

- [SimCLR Paper](https://arxiv.org/abs/2002.05709) - A Simple Framework for Contrastive Learning of Visual Representations
- [STL-10 Dataset](https://cs.stanford.edu/~acoates/stl10/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

## 🐛 Troubleshooting

**Out of Memory Error**:
```bash
# Reduce batch size
python main.py --batch-size 128
```

**CUDA Not Available**:
- Install PyTorch with CUDA support
- Check GPU drivers

**Slow Training**:
- Increase `num_workers` for data loading
- Use mixed precision training (add to `train.py`)

## 📄 License

This project is for educational purposes. Feel free to modify and use as needed.

## 🤝 Contributing

This is a learning project. Feel free to:
- Add more augmentation strategies
- Implement other contrastive learning methods (MoCo, BYOL, etc.)
- Add evaluation metrics
- Improve documentation

---

**Happy Training! 🚀**
