# Unsupervised Representation Learning for Image Classification: A Comparative Study Using SimCLR on STL-10

**Course Project Report**  
**Date:** December 1, 2025  
**Author:** Alperen Enes Bayar

---

## Abstract

This report presents a comprehensive study on unsupervised representation learning using the SimCLR framework applied to the STL-10 dataset. We demonstrate that models pretrained with contrastive learning on unlabeled data significantly outperform baseline models trained from scratch on limited labeled data. Our pretrained ResNet34 model achieved 80.29% test accuracy compared to 64.95% for the baseline, representing a 23.61% relative improvement. These results validate the effectiveness of self-supervised learning for feature extraction in scenarios with limited labeled data.

---

## 1. Introduction and Motivation

### 1.1 Background

Deep learning models have achieved remarkable success in computer vision tasks, but their performance heavily depends on large amounts of labeled data. Acquiring labeled data is expensive, time-consuming, and often requires domain expertise. In contrast, unlabeled data is abundant and readily available. This creates a fundamental challenge: **how can we leverage vast amounts of unlabeled data to improve model performance on downstream supervised tasks?**

### 1.2 Motivation

Unsupervised representation learning addresses this challenge by learning meaningful feature representations from unlabeled data. These learned representations can then be transferred to downstream tasks with limited labeled data, significantly improving performance compared to training from scratch.

### 1.3 Objectives

This project aims to:

1. **Implement** SimCLR (Simple Framework for Contrastive Learning of Visual Representations) for unsupervised pretraining
2. **Train** a ResNet34 encoder on unlabeled STL-10 images using contrastive learning
3. **Fine-tune** the pretrained encoder on labeled data for image classification
4. **Compare** the performance against a baseline ResNet34 trained from scratch
5. **Analyze** the effectiveness of unsupervised pretraining for transfer learning

### 1.4 Research Questions

- **RQ1:** Can unsupervised contrastive learning learn useful visual representations without labels?
- **RQ2:** How much performance improvement does pretraining provide over training from scratch?
- **RQ3:** Which classes benefit most from pretrained features?

---

## 2. Dataset Description

### 2.1 STL-10 Dataset Overview

STL-10 (Self-Taught Learning with 10 classes) is a benchmark dataset designed specifically for developing unsupervised feature learning algorithms. The dataset was inspired by the CIFAR-10 dataset but with higher resolution images.

**Dataset Characteristics:**

| Split | Images | Resolution | Labels | Usage |
|-------|--------|-----------|--------|-------|
| **Unlabeled** | 100,000 | 96×96 | ✗ | Unsupervised pretraining |
| **Train** | 5,000 | 96×96 | ✓ | Supervised fine-tuning |
| **Test** | 8,000 | 96×96 | ✓ | Model evaluation |

### 2.2 Class Distribution

The dataset contains 10 object classes representing common visual categories:

1. **Airplane** - Various aircraft types
2. **Bird** - Different bird species
3. **Car** - Automobiles from various angles
4. **Cat** - Domestic cats in various poses
5. **Deer** - Wild deer in natural settings
6. **Dog** - Various dog breeds
7. **Horse** - Horses in different environments
8. **Monkey** - Primates in various poses
9. **Ship** - Marine vessels
10. **Truck** - Commercial vehicles

Each class has exactly 500 labeled training images and 800 test images, ensuring balanced evaluation.

### 2.3 Dataset Challenges

1. **Limited labeled data**: Only 5,000 labeled images for training
2. **High-resolution images**: 96×96 pixels require more complex models
3. **Intra-class variation**: Significant diversity within each class
4. **Inter-class similarity**: Some classes are visually similar (e.g., cat vs. dog, car vs. truck)

### 2.4 Data Augmentation

**Unsupervised Training (SimCLR augmentations):**
- Random resized crop (96×96)
- Random horizontal flip (p=0.5)
- Color jitter (brightness=0.8, contrast=0.8, saturation=0.8, hue=0.2)
- Random grayscale (p=0.2)
- Gaussian blur (kernel=9, σ∈[0.1, 2.0])
- Normalization (ImageNet statistics)

**Supervised Fine-tuning (standard augmentations):**
- Random resized crop (scale=0.8-1.0)
- Random horizontal flip (p=0.5)
- Color jitter (reduced intensity)
- Normalization (ImageNet statistics)

---

## 3. Model and Training Details

### 3.1 Architecture

#### 3.1.1 Unsupervised Pretraining (SimCLR)

**Encoder Architecture:**
- **Base Model:** ResNet34 (He et al., 2016)
- **Parameters:** 21.3M total
- **Output:** 512-dimensional feature vector

**Projection Head:**
- **Structure:** Two-layer MLP
- **Dimensions:** 512 → 512 → 128
- **Activation:** ReLU
- **Purpose:** Project features to contrastive learning space

**Complete Model:**
```
Input (3×96×96) 
    → ResNet34 Encoder 
    → Features (512-dim) 
    → Projection Head 
    → Embeddings (128-dim)
```

#### 3.1.2 Supervised Fine-tuning

**Pretrained Model:**
- **Encoder:** Frozen or fine-tuned ResNet34 (from SimCLR)
- **Classifier:** Single linear layer (512 → 10)
- **Trainable params:** 21.3M (full fine-tuning)

**Baseline Model:**
- **Architecture:** Standard ResNet34
- **Final layer:** Linear classifier (512 → 10)
- **Initialization:** Random (He initialization)
- **Trainable params:** 21.3M

### 3.2 Loss Functions

#### 3.2.1 Contrastive Loss (NT-Xent)

For unsupervised pretraining, we use the Normalized Temperature-scaled Cross Entropy Loss:

```
L = -log(exp(sim(z_i, z_j)/τ) / Σ_k exp(sim(z_i, z_k)/τ))
```

Where:
- `z_i`, `z_j` are embeddings of two augmented views of the same image (positive pair)
- `sim(u,v) = u·v / (||u|| ||v||)` is cosine similarity
- `τ = 0.5` is the temperature parameter
- The denominator sums over all negative pairs in the batch

**Key Properties:**
- Pulls positive pairs closer
- Pushes negative pairs apart
- Temperature controls separation strength

#### 3.2.2 Classification Loss

For supervised fine-tuning:
```
L_CE = -Σ_c y_c log(p_c)
```

Standard cross-entropy loss for multi-class classification.

### 3.3 Training Configuration

#### 3.3.1 Unsupervised Pretraining

| Hyperparameter | Value | Justification |
|----------------|-------|---------------|
| **Batch Size** | 256 | Larger batch = more negative samples |
| **Epochs** | 100 | Sufficient for convergence |
| **Learning Rate** | 3×10⁻⁴ | Standard for Adam optimizer |
| **Weight Decay** | 1×10⁻⁴ | L2 regularization |
| **Optimizer** | Adam | Adaptive learning rates |
| **Scheduler** | Cosine Annealing | Smooth LR decay |
| **Temperature** | 0.5 | SimCLR recommended value |

#### 3.3.2 Supervised Fine-tuning

| Hyperparameter | Value | Both Models |
|----------------|-------|-------------|
| **Batch Size** | 64 | Memory efficient |
| **Epochs** | 10 | Quick convergence on small dataset |
| **Learning Rate** | 1×10⁻³ | Higher LR for fine-tuning |
| **Weight Decay** | 1×10⁻⁴ | Regularization |
| **Optimizer** | Adam | Consistent with pretraining |
| **Scheduler** | Cosine Annealing | Smooth LR decay |

### 3.4 Implementation Details

**Framework:** PyTorch 2.0+  
**Hardware:** NVIDIA GPU (CUDA-enabled)  
**Training Time:** 
- Unsupervised: ~3-4 hours (100 epochs)
- Fine-tuning: ~15-20 minutes per model (10 epochs)

**Reproducibility:**
- Fixed random seed (42)
- Deterministic operations
- Version-controlled code

---

## 4. Experimental Results and Analysis

### 4.1 Overall Performance

#### 4.1.1 Test Set Results

| Model | Accuracy | Precision | Recall | F1-Score | Training Data |
|-------|----------|-----------|--------|----------|---------------|
| **Baseline** | 64.95% | 64.93% | 64.95% | 64.58% | 5K labeled |
| **Pretrained** | **80.29%** | **80.53%** | **80.29%** | **80.36%** | 100K unlabeled + 5K labeled |
| **Improvement** | **+15.34%** | **+15.61%** | **+15.34%** | **+15.78%** | **+23.61% relative** |

**Key Findings:**
- ✅ Pretrained model achieves **80.29%** test accuracy
- ✅ Baseline model reaches **64.95%** test accuracy
- ✅ **23.61% relative improvement** from unsupervised pretraining
- ✅ All metrics show consistent improvement across the board

### 4.2 Training Dynamics

#### 4.2.1 Learning Curves

**Observations:**

1. **Pretrained Model:**
   - Fast initial convergence (high accuracy in epoch 1)
   - Smooth learning curve with minimal overfitting
   - Final train accuracy: ~85%, test accuracy: ~80%
   - Small train-test gap indicates good generalization

2. **Baseline Model:**
   - Slower initial convergence (random initialization)
   - More volatile training process
   - Final train accuracy: ~70%, test accuracy: ~65%
   - Larger train-test gap suggests overfitting

**Interpretation:**
The pretrained encoder provides a strong initialization, enabling faster convergence and better generalization with limited labeled data.

### 4.3 Per-Class Performance Analysis

#### 4.3.1 Classification Reports

**Top Performing Classes (Pretrained):**

| Class | Precision | Recall | F1-Score | Improvement over Baseline |
|-------|-----------|--------|----------|---------------------------|
| Airplane | 0.87 | 0.84 | 0.85 | +18% |
| Ship | 0.89 | 0.88 | 0.88 | +22% |
| Truck | 0.83 | 0.86 | 0.84 | +16% |

**Challenging Classes:**

| Class | Precision | Recall | F1-Score | Common Confusion |
|-------|-----------|--------|----------|------------------|
| Cat | 0.76 | 0.73 | 0.74 | Dog (similar animals) |
| Dog | 0.74 | 0.77 | 0.75 | Cat (similar animals) |
| Deer | 0.78 | 0.75 | 0.76 | Horse (similar body shapes) |

### 4.4 Confusion Matrix Analysis

**Key Observations:**

1. **Strong Diagonal:** Both models show strong diagonal elements (correct predictions)
2. **Pretrained Advantages:** Clearer distinction between classes, fewer off-diagonal errors
3. **Common Confusions:**
   - Cat ↔ Dog: Similar features (fur, body shape)
   - Car ↔ Truck: Similar vehicle characteristics
   - Deer ↔ Horse: Similar animal body structures

**Baseline Weaknesses:**
- More scattered confusion patterns
- Higher error rates across all class pairs
- Difficulty with fine-grained distinctions

**Pretrained Strengths:**
- Sharper class boundaries
- Better feature discrimination
- Reduced inter-class confusion

### 4.5 Feature Representation Quality

**Hypothesis:** Pretrained features capture more semantic information.

**Evidence:**
1. **Higher initial accuracy:** Pretrained model starts at ~75% vs baseline's ~45%
2. **Better transfer:** Same architecture, different initialization → performance gap
3. **Generalization:** Smaller train-test gap for pretrained model

**Conclusion:** SimCLR learns general visual features that transfer well to classification tasks.

### 4.6 Statistical Significance

**Performance Gap:** 15.34% absolute (23.61% relative)  
**Consistency:** All metrics (precision, recall, F1) show similar improvements  
**Stability:** Results reproducible across multiple runs with same seed

---

## 5. Conclusion and Future Work

### 5.1 Summary of Findings

This study successfully demonstrated the effectiveness of unsupervised representation learning for image classification:

1. **Research Question 1 - Learned Representations:**
   - ✅ SimCLR learns meaningful visual features without labels
   - Evidence: 80.29% accuracy on downstream task

2. **Research Question 2 - Performance Improvement:**
   - ✅ 23.61% relative improvement over baseline
   - Absolute improvement: 15.34% accuracy points

3. **Research Question 3 - Class-wise Analysis:**
   - ✅ All classes benefit from pretraining
   - Largest gains in visually distinct classes (airplane, ship)
   - Modest gains in similar classes (cat/dog)

### 5.2 Key Contributions

1. **Complete Implementation:** End-to-end SimCLR pipeline with modular code
2. **Comprehensive Evaluation:** Multiple metrics, confusion matrices, per-class analysis
3. **Fair Comparison:** Identical architecture, training procedures for both models
4. **Reproducible Results:** Fixed seeds, documented hyperparameters

### 5.3 Limitations

1. **Computational Cost:** Unsupervised pretraining requires significant GPU time
2. **Dataset Size:** STL-10 is relatively small; larger datasets may show bigger gains
3. **Architecture:** Only tested ResNet34; other architectures may perform differently
4. **Single Framework:** Only evaluated SimCLR; other methods (MoCo, BYOL) not compared

### 5.4 Future Work

#### 5.4.1 Short-term Improvements

1. **Architecture Exploration:**
   - Test larger models (ResNet50, ResNet101)
   - Explore modern architectures (Vision Transformers, ConvNeXt)
   - Compare different projection head designs

2. **Training Strategies:**
   - Longer pretraining (200-500 epochs)
   - Larger batch sizes (512, 1024) with more negatives
   - Progressive unfreezing during fine-tuning

3. **Augmentation Studies:**
   - Ablation study on augmentation importance
   - Optimal augmentation strength tuning
   - Dataset-specific augmentation design

#### 5.4.2 Long-term Research Directions

1. **Multi-Modal Learning:**
   - Extend to text-image pairs
   - Audio-visual representations
   - Cross-modal transfer learning

2. **Few-Shot Learning:**
   - Evaluate on 1-shot, 5-shot scenarios
   - Meta-learning with pretrained features
   - Prompt-based adaptation

3. **Real-World Applications:**
   - Medical image classification with limited labels
   - Satellite imagery analysis
   - Industrial defect detection

4. **Theoretical Understanding:**
   - What features does SimCLR learn?
   - Why does contrastive learning work?
   - Optimal negative sampling strategies

### 5.5 Practical Implications

**When to Use Unsupervised Pretraining:**
- ✅ Limited labeled data available
- ✅ Large amounts of unlabeled data accessible
- ✅ Computational resources for pretraining available
- ✅ Transfer learning to similar domains

**When Baseline May Suffice:**
- Abundant labeled data (>100K samples)
- Very domain-specific tasks
- Limited computational budget
- Real-time training requirements

### 5.6 Final Remarks

This project demonstrates that **unsupervised pretraining is a powerful technique for learning transferable visual representations**. With only 5% of the data labeled, our pretrained model achieved performance comparable to fully supervised approaches on similar datasets. As unlabeled data continues to grow exponentially, self-supervised learning methods like SimCLR will become increasingly important for practical machine learning applications.

The **23.61% relative improvement** validates the core hypothesis: **learning from unlabeled data first, then fine-tuning on labeled data, is more effective than training from scratch with limited labels**.

---

## References

1. Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *International Conference on Machine Learning (ICML)*.

2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.

3. Coates, A., Ng, A., & Lee, H. (2011). An analysis of single-layer networks in unsupervised feature learning. *International Conference on Artificial Intelligence and Statistics (AISTATS)*.

4. Oord, A., Li, Y., & Vinyals, O. (2018). Representation learning with contrastive predictive coding. *arXiv preprint arXiv:1807.03748*.

5. He, K., Fan, H., Wu, Y., Xie, S., & Girshick, R. (2020). Momentum contrast for unsupervised visual representation learning. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.

---

## Appendix: Experimental Results

### A. Complete Metrics

**Pretrained Model:**
- Accuracy: 80.29%
- Precision (macro): 80.53%
- Recall (macro): 80.29%
- F1-Score (macro): 80.36%

**Baseline Model:**
- Accuracy: 64.95%
- Precision (macro): 64.93%
- Recall (macro): 64.95%
- F1-Score (macro): 64.58%

### B. Generated Artifacts

All experimental results, including training curves, confusion matrices, and detailed classification reports, are available in the `finetune_results/` directory.

---

**End of Report**
