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
