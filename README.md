# From Autoencoders to U‑Net

This repository contains two complementary projects that explore deep learning architectures for image reconstruction, denoising, classification, and medical image segmentation.  
**Part 1** focuses on fundamental autoencoder models (linear and convolutional) applied to CIFAR‑10 and MNIST, and investigates their impact on downstream classification tasks.  
**Part 2** builds on those concepts to tackle a real‑world medical imaging problem – liver and tumor segmentation from CT scans – progressing from a simple autoencoder to a fully‑featured U‑Net.

---

## Part 1: Autoencoders for Reconstruction, Denoising & Classification

In this part we implement and compare linear and convolutional autoencoders for **reconstruction** and **denoising**, and then evaluate how well the reconstructed (or denoised) images preserve semantic information by feeding them into a CNN classifier.

### Datasets
- **CIFAR‑10**: 32×32 colour images, 10 classes.
- **MNIST**: 28×28 grayscale digits, 10 classes.
- **Noisy MNIST**: Gaussian noise (σ = 0.5) added to the original MNIST images.

### Tasks & Models

| Task | Model | Dataset | Objective |
|------|-------|---------|-----------|
| 1 | Linear Autoencoder (Reconstruction) | CIFAR‑10 | Reconstruct input after flattening |
| 2 | Convolutional Autoencoder (Reconstruction) | CIFAR‑10 | Reconstruct input using conv layers |
| 3 | Linear Autoencoder (Denoising) | MNIST (noisy) | Reconstruct clean digits from noisy input |
| 4 | Convolutional Autoencoder (Denoising) | MNIST (noisy) | Same as task 3, but with conv layers |
| 5 | CNN Classifier | CIFAR‑10 (original, LAE‑recon, CAE‑recon) | Compare classification accuracy |
| 6 | CNN Classifier | MNIST (original, LAE‑denoised, CAE‑denoised) | Compare classification accuracy |
| 7 | Convolutional Autoencoder + Interpolation | CIFAR‑10 | Latent space interpolation (same/different classes) |

### Key Results

#### Task 1 & 2 – Reconstruction Loss (MSE)
| Model | Train Loss (last) | Test Loss (last) | Test Loss (min) |
|-------|-------------------|------------------|-----------------|
| Linear AE (CIFAR‑10) | 0.01315 | 0.01320 | 0.01315 |
| Conv AE (CIFAR‑10)   | 0.00220 | 0.00200 | 0.00200 |

Convolutional autoencoders preserve spatial structure far better than linear ones, achieving an order‑of‑magnitude lower reconstruction error.

#### Task 3 & 4 – Denoising on MNIST
| Model | Train Loss (last) | Test Loss (last) | Test Loss (min) |
|-------|-------------------|------------------|-----------------|
| Linear AE Denoising  | 0.01381 | 0.01371 | 0.01371 |
| Conv AE Denoising    | 0.01110 | 0.01100 | 0.01100 |

Both models successfully remove noise, but the convolutional version yields slightly cleaner reconstructions.

#### Task 5 – Classification on Reconstructed CIFAR‑10
| Test Set | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|----------|----------|-------------------|----------------|------------|
| Original CIFAR‑10 | 75.37% | 0.7703 | 0.7537 | 0.7552 |
| LAE‑reconstructed | 23.79% | 0.3690 | 0.2379 | 0.1482 |
| CAE‑reconstructed | 55.81% | 0.6798 | 0.5581 | 0.5624 |

The linear autoencoder destroys spatial information, making classification only slightly better than random. The convolutional autoencoder retains much more semantic content, though performance still lags behind the original images.

#### Task 6 – Classification on Denoised MNIST
| Test Set | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|----------|----------|-------------------|----------------|------------|
| Original MNIST | 99.30% | 0.9930 | 0.9930 | 0.9930 |
| LAE‑denoised | 95.87% | 0.9591 | 0.9580 | 0.9584 |
| CAE‑denoised | 96.95% | 0.9697 | 0.9690 | 0.9693 |

Because MNIST digits are simple, even linear denoising yields high classification accuracy. The convolutional version still outperforms the linear one, but the gap is much smaller than on CIFAR‑10.

#### Task 7 – Latent Space Interpolation
Interpolating between latent vectors of two CIFAR‑10 images produces smooth transitions, demonstrating that the convolutional autoencoder learns a meaningful, continuous representation. Both same‑class and different‑class interpolations are shown.

---

## Part 2: Medical Image Segmentation – From Autoencoders to U‑Net

This part uses the **LiTS17** dataset (liver and liver tumor segmentation from CT scans) to illustrate how architectural improvements – especially skip connections – are essential for dense prediction tasks.

### Dataset
- **LiTS17**: Contrast‑enhanced CT volumes, each paired with a segmentation mask (0 = background, 1 = liver, 2 = tumor).
- **Challenge**: Severe class imbalance, low contrast boundaries, high inter‑patient variability.

### Models & Progression

1. **Convolutional Autoencoder (Reconstruction)**  
   - Trained to reconstruct CT slices (MSE loss).  
   - Provides a baseline for encoder‑decoder pipelines, but does not learn segmentation.

2. **Denoising Autoencoder**  
   - Adds Gaussian noise during training, forcing the model to learn robust features.  
   - Still only reconstructs images, not segment.

3. **Segmentation Autoencoder**  
   - Same encoder‑decoder structure, but decoder outputs 3‑channel logits (background/liver/tumor).  
   - Trained with Cross‑Entropy loss.  
   - First model that actually learns to segment, but suffers from loss of spatial detail due to the bottleneck.

4. **U‑Net**  
   - Adds skip connections between corresponding encoder and decoder layers.  
   - Preserves high‑resolution features, leading to much sharper boundaries and better detection of small tumors.

### Quantitative Results (Dice Score, liver+tumor average)

| Model | Validation Dice (best) |
|-------|------------------------|
| Segmentation Autoencoder | **0.676** |
| U‑Net | **0.820** |

U‑Net consistently outperforms the plain segmentation autoencoder by a large margin.

### Qualitative Observations
- **Segmentation Autoencoder** predictions often leak outside the liver, miss small tumors, and have blurred boundaries.
- **U‑Net** produces masks that align closely with the ground truth, with crisp edges and better tumor delineation – a direct consequence of skip connections that reintroduce fine spatial information lost during downsampling.

### Export for External Visualization
Predictions are saved as NIfTI files and can be loaded into **MITK** for 3D inspection alongside the original CT volumes and ground truth masks.

---

## Key Takeaways

1. **Autoencoders** learn compact representations, but the quality of those representations depends heavily on the architecture.  
   - Linear autoencoders discard spatial structure, which harms downstream tasks on complex images like CIFAR‑10.  
   - Convolutional autoencoders preserve far more information and are essential for image data.

2. **Denoising** encourages the model to learn meaningful features rather than simply memorising pixel values, improving robustness.

3. For **segmentation**, a plain autoencoder (even with a pixel‑wise loss) is insufficient because the bottleneck loses critical spatial detail.  
   - Skip connections (as in U‑Net) are the key ingredient: they combine global context from deep layers with local detail from early layers, producing accurate, anatomically consistent masks.

4. The progression from reconstruction → denoising → segmentation → U‑Net demonstrates how each architectural choice addresses a specific limitation, culminating in a model that can handle the challenges of medical image segmentation.

---

## Requirements

- Python 3.8+
- PyTorch ≥ 1.9
- torchvision
- numpy, matplotlib, seaborn
- scikit‑learn
- nibabel (for NIfTI files)
- (Optional) MITK for 3D visualisation

Install missing packages with:
```bash
pip install torch torchvision numpy matplotlib seaborn scikit-learn nibabel
```

---

## Repository Structure

```
├── Part1_Autoencoders_Classification.ipynb   # Full notebook for Part 1
├── Part2_Segmentation_UNet.ipynb             # Full notebook for Part 2
├── README.md                                  # This file
└── Outputs/                                    # Saved models, plots, and NIfTI exports (not included)
```

Both notebooks are self‑contained and include all necessary code, visualisations, and analysis.  
They were executed on a CUDA‑capable GPU; for Mac with MPS, uncomment the corresponding device lines.

---

## Author

**Noor Syed**   
