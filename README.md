# ShiftGuard-CV · Vision Perturbation & Robustness Stress Lab

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-2%20Pytest%20Passing-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **A clean test split hides model fragility.**  
> **ShiftGuard-CV** stress-tests computer vision classifiers across **7 real-world image corruptions**—spatial shifts, Gaussian lens blur, center occlusion cutout, sensor noise, and contrast drift—and compares clean-only baselines against multi-perturbation hardened models.

![ShiftGuard-CV Perturbation Grid](assets/perturbation_grid.png)

---

## Verified Robustness Matrix (450 Held-Out Digits)

![ShiftGuard-CV Model Accuracy Heatmap](assets/robustness_heatmap.png)

| Model | Clean | 1px Right | 1px Left | Gaussian Blur | Center Cutout | Sensor Noise | Low Contrast | Mean Perturbed ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LogReg (Clean Only)** | 96.2% | 40.9% | 42.2% | 86.9% | 57.1% | 92.2% | 83.6% | 67.2% |
| **MLP (Clean Only)** | **98.4%** | 44.9% | 41.8% | 88.0% | 59.8% | 92.2% | 74.4% | 66.8% |
| **MLP (ShiftGuard Augmented)** | 97.6% | 96.7% | 96.2% | **96.4%** | 68.4% | 94.2% | **97.8%** | 91.6% |
| **HistGB (ShiftGuard Augmented)** | 97.1% | **96.9%** | **96.9%** | **96.4%** | **71.6%** | **94.4%** | 96.4% | **92.1%** |

### Key Takeaways
1. **Clean Accuracy Doesn't Predict Field Robustness:** The clean-only MLP scored highest on clean digits (`98.4%`), yet lost over **31 percentage points** on average across realistic corruptions (`66.8%`).
2. **Targeted Multi-Corruption Augmentation Recovers +24.8% to +25.3%:** Hardening the training pipeline lifted mean perturbed accuracy to **91.6% (MLP)** and **92.1% (HistGB)**—jumping from `40.9% → 96.9%` on 1px right shifts while retaining `>97%` clean accuracy.
3. **Occlusion Remains the Hardest Failure Mode:** Even hardened global-feature models top out at `71.6%` under a 3×3 center cutout, motivating part-based or convolutional architectures.

---

## 5-Minute Quickstart

```bash
pip install -r requirements.txt

# Run unit & robustness assertions
pytest -v

# Regenerate perturbation grid, heatmap, social preview & JSON results
python generate_visuals.py

# Launch interactive Streamlit corruption lab
streamlit run app.py
```
