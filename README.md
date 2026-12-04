# SVEAD: Stochastic Voronoi Ensembles for Anomaly Detection

[![License: CC BY-NC-ND 4.0](https://img.shields.io/badge/License-CC%20BY--NC--ND%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-nd/4.0/)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

Official implementation of **Stochastic Voronoi Ensembles for Anomaly Detection** (AAAI 2027).

## Algorithm Overview

SVEAD builds an ensemble of random Voronoi partitions. In each partition, it samples data points as anchors and assigns every point to its nearest anchor. A point is scored by:

1. **Relative position**: its distance to the anchor divided by the largest anchor distance in its cell;
2. **Cell scale**: the mean anchor distance of its cell divided by the largest mean anchor distance over all cells of all partitions;
3. **Ensemble averaging**: the product of the two terms, averaged over all partitions.

A cell containing only its anchor gives that anchor a score of 1.

## Installation

```bash
pip install torch numpy scikit-learn
```

Minimum versions: Python 3.8, PyTorch 2.0, NumPy 1.20, scikit-learn 1.0 (only needed for evaluation).

## Quick Start

```python
import numpy as np
from svead import SVEAD

X = np.random.randn(10000, 10)

model = SVEAD(max_samples=18, n_estimators=256, random_state=42)
model.fit(X)

scores = model.decision_function()    # scores of the fitted data
# scores = model.decision_function(X_new)  # scores of new points
```

Higher scores indicate more anomalous points.

## Parameters

| Parameter | Description | Default |
|-|-|-|
| `max_samples` | Number of anchors per partition, m | 18 |
| `n_estimators` | Number of partitions, t | 256 |
| `random_state` | Random seed for anchor sampling | None |

For large inputs, `decision_function(X, batch_size=10000)` scores points in batches; a smaller `batch_size` uses less memory.

SVEAD runs on CUDA when available and otherwise on CPU. The selected device is stored in `model.device`.

## Reproducing the Paper Results

`reproduce.py` follows the protocol of the paper: features are standardized with `StandardScaler` on all observations, SVEAD uses m = 18 and t = 256, each dataset is fitted and scored on all of its observations, labels are used only for evaluation, and AUC-ROC and AUC-PR (average precision) are averaged over the seeds 42, 123, 456, 789 and 1024.

```bash
python reproduce.py                          # downloads and runs 14 small ADBench datasets
python reproduce.py --data_dir path/to/npz   # runs on all ADBench .npz files in a folder
```

Datasets are from [ADBench](https://github.com/Minqi824/ADBench). Results on CPU and GPU may differ in the fourth decimal on very small datasets because of floating-point differences.

## Demo

`demo.ipynb` reproduces the anomaly score heatmaps on calligraphy pixel data, comparing iNNE, ADERH and SVEAD.

## Citation

```bibtex
@inproceedings{cao2027stochastic,
  title={Stochastic Voronoi Ensembles for Anomaly Detection},
  author={Cao, Yang and Yang, Sikun and Li, Zhong and Yang, Yujiu},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## License

This project is licensed under CC BY-NC-ND 4.0. See the [LICENSE](LICENSE) file for details.
