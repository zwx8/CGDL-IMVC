# CGDL-IMVC

[English](README.md) | [中文](README_zh.md)

**Credibility-Guided Dual-Level Learning for Incomplete Multi-View Classification**

Wenxin Zhang, Qingbei Guo, Tianhong Zhang — University of Jinan

## Overview
CGDL-IMVC combines feature-level credibility estimation, sample- and view-level reliable priors, teacher–student alignment, and credibility-guided dynamic fusion.

![Figure 2: Overall architecture](assets/architecture.png)

## Release scope
This release organizes the supplied complete-view training script and model with greedy cosine-similarity matching. The original trainer referenced an unavailable `model_woSim.py`; it now imports the supplied `model.py`. Historical equivalence of that pairing has not been confirmed. Missing-view generation, mean imputation, ablation and plotting scripts were not supplied. This is not a full reproduction package.

## Installation and usage
Use a single GPU (the paper used an RTX 3090). Original dependency versions are unavailable. See [dataset preparation](dataset/README.md).
```bash
pip install -r requirements.txt
python train.py --dataset Scene15 --features-root ./dataset
python train.py --dataset Animal --features-root ./dataset
python train.py --dataset LandUse_21 --features-root ./dataset
python train.py --dataset Caltech101_20 --features-root ./dataset
```

The supplied trainer uses ten stratified random 80/20 splits, seed 42, final-epoch accuracy and population standard deviation. Dataset presets override some CLI options. Original full-dataset MinMax scaling before splitting is retained; it is not train-only scaling.

## Published results
Accuracy (%) from paper Table 1, not newly reproduced results.

| Dataset | η=0 | η=0.1 | η=0.5 |
|---|---:|---:|---:|
| Scene15 | 84.06 ± 1.09 | 81.36 ± 1.15 | 67.18 ± 1.65 |
| Animal | 88.99 ± 0.53 | 84.92 ± 0.38 | 70.62 ± 0.74 |
| LandUse_21 | 82.00 ± 1.21 | 75.71 ± 2.27 | 57.24 ± 2.11 |
| Caltech101_20 | 96.11 ± 0.41 | 95.69 ± 0.63 | 89.79 ± 0.82 |

![Figure 1: Credibility analysis](assets/credibility_analysis.png)

![Figure 3: Missing-rate comparison](assets/missing_rate_comparison.png)

![Figure 4: Ablation study](assets/ablation_study.png)

![Figure 5: Credibility selection ablation](assets/credibility_ablation.png)

See [experiment mapping](PAPER_EXPERIMENTS.md). Figures are from the camera-ready paper; confirm redistribution rights before publication. License pending author approval.
