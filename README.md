# Convolutional Neural Networks on Randomized Data

## 📖 Overview

This project investigates how **spatial structure** in images affects the performance of different neural network architectures. By applying various pixel permutation strategies to standard image datasets, we compare the robustness of **CNNs**, **MLPs**, and **Dilated CNNs** when spatial information is progressively destroyed.

> **Course:** COMP7404 — Computational Intelligence and Machine Learning  
> **Key Question:** Why do CNNs outperform MLPs on natural images, but lose their advantage on spatially randomized data?

## 🔬 Experiments

### Datasets
- **MNIST** (handwritten digits)
- **FashionMNIST** (clothing items)
- **CIFAR-10** (natural images)

All images are resized/padded to **32×32** for consistency.

### Models

| Model | Description |
|-------|-------------|
| **VGG16Net** | VGG16-style CNN adapted for 32×32 input |
| **MLPNet** | Fully-connected network (3 hidden layers, 512 units each) |
| **DilatedCNN** | 2-layer dilated convolution (64 filters, 4×4 kernel, dilation=4) |

### Permutation Strategies

| Strategy | Function | Effect |
|----------|----------|--------|
| Global pixel shuffle | `pixel_permute()` | Destroys all spatial structure |
| Patch permute | `patch_permute()` | Shuffles n×n image blocks |
| Local pixel swap | `apply_local_swap()` | Swaps pixels within distance D |

### Generated Figures

| Figure | Description |
|--------|-------------|
| **Figure 5** | Original vs. pixel-wise randomized CIFAR-10 images |
| **Figure 9** | Local pixel swap visualization (distance = 1, 4, 16) |
| **Learning Curves** | CNN vs. MLP vs. Dilated CNN accuracy over epochs |
| **Confusion Matrices** | Per-class accuracy heatmaps |

## 📂 Repository Structure

## 🚀 How to Run
### Step 1: Open the notebook
jupyter notebook "COMP7404.ipynb" , This file contains all the code for Experiments 1, 2, 3, and 4.
### Step 2: Run Cell 0 first
⚠️ Cell 0 (Public Base) must be executed first every time — it initializes all imports, global configurations, model definitions, training utilities, and visualization tools.
### Step 3: Run experiment cells
Each subsequent cell generates specific figures (Fig 5, Fig 9, learning curves, confusion matrices, etc.)
Key Hyperparameters
NUM_EPOCHS   = 400    # Paper setting (use 50-100 for quick test)
BATCH_SIZE   = 128
LR           = 1e-4
WEIGHT_DECAY = 1e-6
SEED         = 42
EVAL_EVERY   = 2      # Evaluate test accuracy every N epochs
### Hardware
Recommended: Colab GPU (e.g., H100 GPU )
Training 400 epochs on CPU is very slow
## 📊 Key Findings
CNNs excel on natural images — they exploit local spatial correlations through convolutional filters
Pixel permutation eliminates CNN advantage — when spatial structure is destroyed, CNN accuracy drops significantly while MLP performance remains relatively stable
Dilated CNNs capture larger receptive fields but still rely on spatial regularity
Local swaps with small distance preserve enough structure for CNNs to maintain partial advantage
### 📸 Sample Outputs
Figure 5 — Pixel Shuffle Visualization
Original CIFAR-10 images (left) vs. globally pixel-shuffled versions (right), demonstrating complete destruction of spatial structure.
Figure 9 — Local Pixel Swap
Progressive degradation of spatial information:
d=1: Nearly identical to original
d=4: Mild distortion, local features partially preserved
d=16: Heavy distortion, structure largely destroyed
## 📄 License
This project is for academic purposes (COMP7404 coursework, HKU).
