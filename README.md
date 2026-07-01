# AML-Uncertainty-Study

**Pathology Foundation Models Produce Structured Uncertainty Reflecting Morphological Transitions in Acute Myeloid Leukaemia Cytology**

> Aadil Rashid Bhat — Department of Computer Sciences, University of Kashmir  
> ORCID: [0000-0003-0474-2370](https://orcid.org/0000-0003-0474-2370)  
> Manuscript submitted to *Computers in Biology and Medicine* (Elsevier)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AadilRashid/AML-Uncertainty-Study/blob/main/AML_LMU_Uncertainty_Experiment.ipynb)

---

## Overview

This repository contains the code for a systematic comparison of three backbone architectures for unsupervised AML cytomorphology analysis:

| Backbone | Training Data | ARI (c=15) | KW H (uncertainty) |
|----------|--------------|-----------|-------------------|
| ResNet50 | ImageNet | 0.041 | 38.8 |
| DINOv2-large | ImageNet (self-sup.) | 0.033 | 31.0 |
| **Virchow2** | **3.1M pathology WSIs** | **0.113** | **178.2** |

**Primary finding** (confirmed across 5 seeds): Virchow2 produces strongly structured, cell-type-specific uncertainty (H=178.2, p=1.5×10⁻³⁰). Transitional cell types exhibit significantly higher uncertainty than stable mature types (p=4.3×10⁻¹⁵).

**Secondary finding**: Internal clustering metrics and biological alignment are dissociated — DINOv2 achieves the best internal metrics (Silhouette=0.522) yet the worst biological alignment (ARI=0.033).

---

## Repository Structure

```
AML-Uncertainty-Study/
├── AML_LMU_Uncertainty_Experiment.ipynb  ← Full Colab experiment notebook
├── generate_figures.py                    ← Publication figure generation
├── build_notebook.py                      ← Notebook build script
├── requirements.txt
└── README.md
```

---

## Quick Start

### Run in Google Colab

Click the badge above or open:  
**https://colab.research.google.com/github/AadilRashid/AML-Uncertainty-Study/blob/main/AML_LMU_Uncertainty_Experiment.ipynb**

Set Runtime → T4 GPU. In Cell 4 set:
```python
BACKBONE   = 'resnet50'   # or 'virchow2' or 'dinov2'
USE_KAGGLE = True
```

Add your Kaggle token in Cell 5. Dataset: `walkersneps/aml-cytomorphology-lmu`

### Generate figures locally

```bash
pip install -r requirements.txt
python generate_figures.py
```

Requires result ZIPs from Colab runs placed in `results/` folder.

---

## Dataset

**AML-Cytomorphology_LMU** — 17,447 single-cell images from 100 AML patients, 15 expert cell-type labels.  
Available from: https://doi.org/10.1038/s42256-019-0101-9  
Kaggle: `walkersneps/aml-cytomorphology-lmu`

---

## Backbones

| Backbone | HuggingFace | Access |
|----------|-------------|--------|
| ResNet50 | torchvision | Open |
| DINOv2-large | `facebook/dinov2-large` | Open |
| Virchow2 | `paige-ai/Virchow2` | Free registration required |

---

## Key Results

### Uncertainty per cell type (Virchow2)

| Cell Type | Stage | Mean Ω | Status |
|-----------|-------|--------|--------|
| PMB (Promyeloblast) | 2 | 0.300 | Lowest — confident |
| MMZ (Metamyelocyte) | 5 | 0.570 | High — transitional |
| EOS (Eosinophil) | 7 | 0.598 | Highest — ambiguous |

Transitional cells: Ω=0.384 vs Stable cells: Ω=0.313 (p=4.3×10⁻¹⁵)

### Multi-seed reproducibility (Virchow2, 5 seeds)

| Metric | Mean | Std |
|--------|------|-----|
| ARI (c=2) | 0.016 | 0.006 |
| NMI (c=2) | 0.042 | 0.012 |
| Silhouette | 0.583 | 0.049 |

---

## Citation

```bibtex
@article{bhat2025aml_uncertainty,
  title   = {Pathology Foundation Models Produce Structured Uncertainty
             Reflecting Morphological Transitions in Acute Myeloid
             Leukaemia Cytology},
  author  = {Bhat, Aadil Rashid},
  journal = {Computers in Biology and Medicine},
  year    = {2025},
  note    = {Under review}
}
```

---

## Related Repository

FuzzyGNN-Clust (the clustering framework used in this study):  
https://github.com/AadilRashid/FuzzyGNN-Clust

---

## License

MIT License
