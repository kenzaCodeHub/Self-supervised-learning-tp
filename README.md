# Self-Supervised Visual Representation Learning — Comparative Study

A comparative study of self-supervised learning methods for image classification, evaluating **Context Encoder**, **Rotation Prediction**, **SimCLR**, and a custom **Relative Patch Prediction** task on CIFAR-10 and STL-10.

*Based on the [CS294-158 (Berkeley)](https://sites.google.com/view/berkeley-cs294-158-sp20/home) framework, adapted for Université Paris Cité.*

## Objective

Compare how different self-supervised pretext tasks learn visual representations, and evaluate their quality through linear classification and transfer learning.

## Methods Explored

### 1. Context Encoder [[Pathak et al., 2016]](https://arxiv.org/abs/1604.07379)
- Pretext task: reconstruct masked (inpainted) image regions
- Representation: bottleneck layer of the encoder–decoder architecture

### 2. Rotation Prediction [[Gidaris et al., 2018]](https://arxiv.org/abs/1803.07728)
- Pretext task: predict the rotation angle (0°, 90°, 180°, 270°) applied to an image
- Representation: convolutional feature maps from later layers

### 3. SimCLR [[Chen et al., 2020]](https://arxiv.org/abs/2002.05709)
- Pretext task: contrastive learning with augmented image pairs
- Representation: encoded vector before the projection head

### 4. Relative Patch Prediction *(custom implementation)*
- Pretext task: predict the spatial relationship between image patches
- Trained from scratch on CIFAR-10

## Evaluation Protocol

All representations are evaluated using:
- **Linear classification** (frozen backbone + trained linear layer) on CIFAR-10
- **Nearest neighbors** in latent space for qualitative assessment
- **Transfer learning** on STL-10 to test generalization

## Results

### CIFAR-10

| Model | Top-1 Accuracy | Top-5 Accuracy |
|---|---|---|
| Context Encoder | 45.77% | 90.29% |
| Rotation Prediction | 79.91% | 99.12% |
| **SimCLR** | **92.84%** | **99.86%** |
| Relative Patch Prediction | 32.56% | 83.05% |

### STL-10 (transfer)

| Model | Top-1 Accuracy | Top-5 Accuracy |
|---|---|---|
| Context Encoder | 16.61% | 64.33% |
| Rotation Prediction | 34.53% | 69.73% |
| **SimCLR** | **45.55%** | **69.35%** |
| Relative Patch Prediction | 18.11% | 67.89% |

SimCLR consistently outperforms other methods on both datasets. Transfer to STL-10 shows a significant drop for all models, highlighting the domain gap.

## Additional Topics Covered

- **Downstream task**: semantic segmentation on Pascal VOC 2012 using SimCLR (ResNet50) as a frozen backbone with a U-Net decoder
- **Avoiding trivial representations**: analysis of chromatic aberration exploits and color intensity histogram shortcuts, with mitigations (color dropping, color jittering)

## Tech Stack

Python, PyTorch, torchvision, SimCLR, Matplotlib, Seaborn, Google Colab (GPU)

## References

1. Pathak et al. — *Context Encoders: Feature Learning by Inpainting* (CVPR 2016)
2. Gidaris et al. — *Unsupervised Representation Learning by Predicting Image Rotations* (2018)
3. Chen et al. — *A Simple Framework for Contrastive Learning of Visual Representations (SimCLR)* (2020)
4. Noroozi & Favaro — *Unsupervised Visual Representation Learning by Context Prediction* (2016)
