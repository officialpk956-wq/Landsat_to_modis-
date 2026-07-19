# 🌍 MODIS → Landsat LST Super-Resolution

> **Learning to reconstruct high-resolution Land Surface Temperature (LST) from coarse MODIS observations using deep learning and rigorous small-data validation.**

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-red?style=for-the-badge)
![Remote Sensing](https://img.shields.io/badge/Remote-Sensing-success?style=for-the-badge)
![Validation](https://img.shields.io/badge/7--Fold-LOSO-orange?style=for-the-badge)

</p>

---

## 📖 Overview

MODIS provides frequent **1 km** Land Surface Temperature (LST) observations, while Landsat captures much finer **30 m** thermal detail. After resampling, MODIS appears as large blocky regions with almost no spatial structure.

This project investigates whether deep learning can recover Landsat-quality thermal detail from these coarse MODIS observations despite a **4.76–14.95°C scene-dependent temperature offset** caused by different satellite acquisition times.

---

## 🎯 Highlights

- 🌍 **7** co-located MODIS–Landsat scene pairs (2022–2023)
- 🔬 **7-Fold Leave-One-Scene-Out** validation
- 🧩 64×64 patch-based training with 8× geometric augmentation
- 📊 Comprehensive evaluation using **RMSE, MAE, SSIM, PSNR & Gradient Correlation**
- 📈 Includes **successful and failed experiments** for full research transparency
- 🛰️ Comparison against the classical **STARFM** remote sensing baseline

---

## 🏗️ Pipeline

```text
MODIS LST (1 km)
        │
        ▼
 Patch Extraction
        │
        ▼
 Deep Learning Models
 (SRCNN • UNet • Guided UNet)
        │
        ▼
 Residual Guided UNet
        │
        ▼
 Landsat-like 30 m LST
```

---

## 🧠 Models Explored

| Stage | Model | Status |
|-------|-------|--------|
| 1 | Identity / Bias Correction / Bicubic | ✅ Baselines |
| 2 | SRCNN | ✅ |
| 3 | Plain UNet | ✅ |
| 4 | DOY-UNet | ❌ Rejected |
| 5 | UNet + PatchGAN | ❌ Rejected |
| 6 | Phase A Diagnostics | ✅ |
| 7 | Guided UNet | ✅ |
| 8 | STARFM Baseline | ✅ |
| **9** | **Residual Guided UNet** | ⭐ Final Model |

---

## 📊 Results

| Model | RMSE ↓ | SSIM ↑ | Grad Corr ↑ |
|------|-------:|-------:|------------:|
| Identity | 12.39 | 0.812 | 0.005 |
| Bias Corrected | 3.08 | 0.927 | 0.005 |
| SRCNN | 2.04 | 0.934 | 0.003 |
| Plain UNet | 2.03 | 0.918 | 0.003 |
| Guided UNet | 2.03 | 0.943 | 0.361 |
| STARFM* | 4.13 | 0.958 | **0.714** |
| **Residual Guided UNet** | **1.90** | **0.962** | **0.449** |

> ⭐ Residual Guided UNet achieves the best overall balance between numerical accuracy and spatial detail reconstruction.

---

## 📁 Repository

```text
.
├── Data/
├── src/
│   ├── models/
│   ├── dataset.py
│   ├── train.py
│   ├── predict.py
│   ├── phaseA_diagnostics.py
│   ├── phaseB_guided_unet.py
│   ├── phaseC_residual_guided_unet.py
│   └── starfm_baseline.py
├── outputs/
├── FINDINGS.md
├── PRD.md
├── TECH_STACK.md
└── README.md
```

---

## ⚙️ Tech Stack

- **Python 3.11**
- **PyTorch (CPU)**
- Rasterio
- Scikit-Image
- SciPy
- Pandas
- Matplotlib

---

## 🔍 Key Findings

- Residual learning outperformed direct prediction.
- Historical texture guidance dramatically improved spatial detail.
- Larger models were **not** better than smaller ones.
- **Data quality and target formulation mattered more than model size.**
- LOSO validation prevented leakage and provided reliable evaluation.

---

## ⚠️ Limitations

- Only **7** scene pairs available.
- CPU-only training.
- One scene (**240223**) remains an unexplained outlier despite extensive investigation.

---

## 📚 Citation

```bibtex
@misc{modis-landsat-superresolution,
  title={MODIS to Landsat Land Surface Temperature Super-Resolution},
  author={Your Name},
  year={2026}
}
```

---

<p align="center">
<b>Built with PyTorch • Remote Sensing • Reproducible Research</b>
</p>
