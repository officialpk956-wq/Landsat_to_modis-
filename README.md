# MODIS → Landsat Land Surface Temperature Super-Resolution

> **Learning high-resolution Land Surface Temperature (LST) from coarse MODIS observations using deep learning, rigorous small-data evaluation, and classical remote sensing baselines.**

---

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-red)
![Remote Sensing](https://img.shields.io/badge/Remote-Sensing-green)
![Validation](https://img.shields.io/badge/Validation-7--Fold%20LOSO-orange)
![License](https://img.shields.io/badge/Status-Research-lightgrey)

</p>

---

## Overview

Land Surface Temperature (LST) is one of the most widely used products in environmental monitoring, agriculture, climate science, and urban heat island analysis.

While **Landsat** provides detailed **30 m** thermal imagery, its revisit frequency is relatively low. **MODIS**, on the other hand, offers much higher temporal coverage but at a much coarser spatial resolution of approximately **1 km**.

After resampling MODIS onto the Landsat grid, every MODIS pixel becomes a large block of nearly identical values spanning roughly **31 × 31 Landsat pixels**, effectively removing all fine spatial detail.

This project investigates whether a neural network can learn to reconstruct Landsat-quality thermal structure directly from these blocky MODIS observations.

Unlike many super-resolution problems, this task is complicated by a large **scene-dependent temperature offset** caused by different satellite overpass times.

Across the seven available scene pairs, this offset ranges from approximately **4.76°C to 14.95°C**, meaning the model must simultaneously learn

- global temperature correction,
- local spatial sharpening,
- and fine-scale thermal texture reconstruction.

---

# Problem Illustration

```
MODIS (1 km)
████████████
████████████
████████████

↓

Resampled to 30 m Grid
□□□□□□□□□□□□□□□□□□□□
□□□□□□□□□□□□□□□□□□□□
□□□□□□□□□□□□□□□□□□□□

↓

Desired Output
▒▒▓▓██▓▒▒░░
▒▓████▓▒░░░
▓██████▓▒░░
```

The objective is **not** traditional image upscaling.

Instead, the network learns a mapping from coarse thermal measurements to physically meaningful high-resolution temperature fields.

---

# Dataset

The project uses **7 co-located Landsat/MODIS scene pairs** covering **2022–2023**.

| Property | Value |
|----------|-------|
| Study area | Ranchi, Jharkhand, India |
| CRS | EPSG:32645 |
| Data format | Float32 GeoTIFF |
| Variable | Land Surface Temperature (°C) |
| NoData value | −3.4×10³⁸ |
| Registration | Already perfectly aligned |
| Total scene pairs | 7 |

### Scene dates

| Date |
|------|
| 130222 |
| 180422 |
| 200522 |
| 141222 |
| 240223 |
| 070523 |
| 171223 |

The dataset naturally forms two repeated monitoring sites:

- **4 scenes**
- **3 scenes**

which later become important when comparing against STARFM.

---

# Why This Problem Is Difficult

Most image super-resolution assumes

- identical acquisition time,
- identical illumination,
- identical global intensity statistics.

This problem violates those assumptions.

The two satellites observe the same location **hours apart**, producing large thermal shifts that vary from scene to scene.

The network therefore has to learn

- temperature calibration,
- spatial reconstruction,
- and scene generalization

using only **seven observations**.

---

# Validation Strategy

With only seven scenes available, conventional train/test splitting would produce severe data leakage.

Instead, the project uses **Leave-One-Scene-Out Cross Validation (LOSO).**

For every experiment:

- 6 dates are used for training
- 1 unseen date is held out for testing
- repeated for all 7 scenes

This guarantees that **no neighboring patches from the same satellite acquisition appear in both training and testing.**

---

# Data Pipeline

### Patch extraction

- 64 × 64 patches
- stride = 32
- 50% overlap
- ≥95% valid pixels

### Data augmentation

Physical temperatures cannot be arbitrarily transformed.

Therefore only geometric augmentation is used.

- Horizontal flip
- Vertical flip
- Rotations
- Dihedral augmentation (8 variants)

No brightness, contrast or color augmentation is applied.

---

# Normalization

Both sensors share a single global normalization

```
[-10°C, 60°C]
        ↓
     [0,1]
```

Per-scene normalization is intentionally avoided because it would remove the very temperature offset the network must learn.

---

# Methodology

The project evolved through several stages rather than relying on a single architecture.

Negative results were retained and analyzed rather than discarded.

---

## Stage 1 — Classical Baselines

- Identity
- Bias correction
- Bicubic smoothing

These establish lower performance bounds.

---

## Stage 2 — SRCNN

A lightweight convolutional super-resolution network.

Approximately **57K parameters**.

This is the first learned model to outperform all classical baselines.

---

## Stage 3 — Plain UNet

Encoder-decoder architecture with skip connections.

Approximately **1.8 million parameters**.

Despite being nearly **30× larger than SRCNN**, it achieves almost identical RMSE.

This demonstrates that **model capacity is not the primary bottleneck.**

---

## Stage 4 — DOY-UNet (Rejected)

Additional day-of-year sine/cosine channels were introduced to help model seasonal variation.

Instead, the network memorized scene identities.

Performance deteriorated dramatically.

This approach was abandoned.

---

## Stage 5 — UNet + PatchGAN (Rejected)

A pix2pix-style adversarial framework.

The discriminator rapidly overfit the tiny dataset.

Training became unstable.

Gradient correlation became negative.

The adversarial formulation was rejected.

---

## Stage 6 — Phase A Diagnostics

Before designing another network, the project shifted to data analysis.

Questions investigated:

- Is temperature offset explained by scene temperature?
- Is offset spatially uniform?
- Is thermal texture consistent across dates?

Key finding:

> High-frequency spatial detail remains remarkably stable across repeated observations of the same site.

This insight motivated the next model.

---

## Stage 7 — Guided UNet

A second input channel containing

> leave-one-out average high-frequency texture from other dates

was introduced.

This dramatically improved the model's ability to reconstruct realistic spatial detail.

---

## Stage 8 — STARFM Baseline

Implementation of the classical

**Spatial and Temporal Adaptive Reflectance Fusion Model**

for comparison against learning-based methods.

STARFM performs exceptionally well when sufficient historical reference scenes are available, but degrades sharply for the smaller site group.

---

## Stage 9 — Residual Guided UNet

Instead of predicting absolute Landsat temperature,

the network predicts only the residual above a simple bias-corrected MODIS estimate.

This formulation became the best-performing model in the project.

It simultaneously improved

- RMSE
- SSIM
- spatial detail reconstruction

without introducing additional instability.

---

# Evaluation Metrics

The project reports

| Metric | Purpose |
|---------|----------|
| RMSE | Overall error |
| MAE | Absolute error |
| Bias | Temperature offset |
| PSNR | Image fidelity |
| SSIM | Structural similarity |
| Gradient Correlation | Spatial detail reconstruction |

---

## Gradient Correlation

One contribution of this work is using **gradient correlation** as a diagnostic metric.

Instead of measuring temperature accuracy alone,

it evaluates whether reconstructed thermal edges actually resemble Landsat.

A model can achieve excellent RMSE while producing overly smooth images.

Gradient correlation exposes this failure mode.

---

# Results

| Model | RMSE (°C) | SSIM | Gradient Corr |
|-------|----------:|------:|-------------:|
| Identity | 12.39 | 0.812 | 0.0051 |
| Bias Corrected | 3.08 | 0.927 | 0.0051 |
| Bicubic | 12.39 | 0.814 | 0.0075 |
| SRCNN | 2.04 | 0.934 | 0.0032 |
| Plain UNet | 2.03 | 0.918 | 0.0028 |
| Guided UNet | 2.03 | 0.943 | 0.361 |
| STARFM* | 4.13 | 0.958 | 0.714 |
| **Residual Guided UNet** | **1.90** | **0.962** | **0.449** |

> *STARFM dominates the larger 4-scene site but fails catastrophically on the smaller 3-scene site due to insufficient reference imagery.

---

# Statistical Validation

The improvement in gradient correlation between

- Plain UNet
- Guided UNet

was evaluated using a paired **Wilcoxon Signed-Rank Test**.

Result:

```
p = 0.0156
```

This is the strongest possible significance achievable with seven folds and indicates that every held-out scene improved.

---

# Repository Structure

```text
.
├── Data/
│   ├── Landsat/
│   └── MODIS/
│
├── src/
│   ├── config.py
│   ├── data_io.py
│   ├── data_audit.py
│   ├── dataset.py
│   ├── metrics.py
│   ├── baselines.py
│   ├── train.py
│   ├── predict.py
│   ├── predict_guided.py
│   ├── phaseA_diagnostics.py
│   ├── phaseB_guided_unet.py
│   ├── phaseC_residual_guided_unet.py
│   ├── starfm_baseline.py
│   ├── significance_test.py
│   ├── consolidated_table.py
│   ├── qualitative_figure.py
│   │
│   └── models/
│       ├── srcnn.py
│       ├── unet.py
│       └── gan.py
│
├── outputs/
│   └── comparisons/
│
├── FINDINGS.md
├── PRD.md
├── MEMORY.md
├── EXECUTION_PLAN.md
├── TECH_STACK.md
└── README.md
```

---

# Tech Stack

| Category | Libraries |
|-----------|-----------|
| Deep Learning | PyTorch |
| Geospatial | Rasterio, TIFFFile |
| Image Processing | scikit-image |
| Statistics | SciPy |
| Data Analysis | Pandas |
| Visualization | Matplotlib |

Environment:

- Python 3.11
- CPU-only training
- No cloud services
- No paid APIs

---

# Key Findings

- Larger models did not outperform smaller ones.
- Data quantity, not model capacity, is the limiting factor.
- Per-scene normalization causes information leakage.
- Spatial texture remains surprisingly stable across repeated observations.
- Guiding the network with historical texture greatly improves structural reconstruction.
- Residual learning improves both numerical accuracy and image quality simultaneously.
- Classical STARFM remains highly competitive when sufficient historical reference imagery exists.

---

# Limitations

This repository intentionally reports its limitations.

- Only **7 scene pairs** are available.
- Training is performed entirely on CPU.
- One scene (**240223**) remains an unresolved outlier despite extensive investigation.
- The anomaly could not be explained by seasonality, weather, or scene temperature.
- The most likely explanation is a different MODIS acquisition/product, but this cannot be verified from the available metadata.

---

# Future Work

Potential extensions include

- larger multi-site datasets,
- Sentinel-3 integration,
- uncertainty estimation,
- physics-informed loss functions,
- transformer-based architectures,
- multi-temporal sequence models,
- and hybrid STARFM–deep learning approaches.

---

# Research Philosophy

A central goal of this repository is **reproducible scientific investigation**, not simply achieving the lowest error.

Accordingly, the repository includes:

- rigorous Leave-One-Scene-Out validation,
- negative experimental results,
- statistical significance testing,
- data diagnostics before model redesign,
- classical remote sensing baselines,
- and complete documentation of experimental decisions.

The strongest outcome of this project is not only the final **Residual Guided UNet**, but the evidence-driven process used to reach it.

---

## Citation

If you find this repository useful for your research, please consider citing it after publication.

```bibtex
@misc{modis_landsat_super_resolution,
  title={MODIS to Landsat Land Surface Temperature Super-Resolution},
  author={Your Name},
  year={2026},
  note={Research Repository}
}
```

---

## Acknowledgements

This work builds upon publicly available satellite observations from the **MODIS** and **Landsat** missions and draws inspiration from both classical spatiotemporal fusion methods and modern deep learning approaches for remote sensing image reconstruction.
