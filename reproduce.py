"""
Reproduce the SVEAD results reported in the AAAI 2027 paper on ADBench datasets.

Protocol (same as the paper):
  * features standardized with StandardScaler on all observations
  * SVEAD with m = 18 anchors and t = 256 partitions
  * each detector is fitted on all observations, which are then scored
  * labels are used only to compute AUC-ROC and AUC-PR (average precision)
  * results averaged over 5 seeds: 42, 123, 456, 789, 1024

Usage:
  python reproduce.py                          # downloads a few small ADBench datasets
  python reproduce.py --data_dir path/to/npz   # runs on every .npz file in a folder
  python reproduce.py --datasets 6_cardio 38_thyroid

Each .npz file must contain arrays X (features) and y (labels, 1 = anomaly),
as in ADBench (https://github.com/Minqi824/ADBench).
"""
import argparse
import glob
import os
import urllib.request

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from svead import SVEAD

ADBENCH_URL = "https://raw.githubusercontent.com/Minqi824/ADBench/main/adbench/datasets/Classical/{}.npz"
DEFAULT_DATASETS = [
    "4_breastw", "6_cardio", "14_glass", "15_Hepatitis", "18_Ionosphere",
    "21_Lymphography", "29_Pima", "37_Stamps", "38_thyroid", "39_vertebral",
    "40_vowels", "42_WBC", "43_WDBC", "45_wine",
]
SEEDS = [42, 123, 456, 789, 1024]


def download(names, folder):
    os.makedirs(folder, exist_ok=True)
    for name in names:
        path = os.path.join(folder, name + ".npz")
        if not os.path.exists(path):
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(ADBENCH_URL.format(name), path)


def evaluate(path, m, t):
    data = np.load(path, allow_pickle=True)
    X = StandardScaler().fit_transform(data["X"].astype(np.float64)).astype(np.float32)
    y = data["y"].astype(int).ravel()
    roc, pr = [], []
    for seed in SEEDS:
        scores = SVEAD(max_samples=m, n_estimators=t, random_state=seed).fit(X).decision_function()
        roc.append(roc_auc_score(y, scores))
        pr.append(average_precision_score(y, scores))
    return X.shape, np.mean(roc), np.std(roc), np.mean(pr), np.std(pr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="ADBench file names without .npz; default: a set of small datasets")
    ap.add_argument("--m", type=int, default=18)
    ap.add_argument("--t", type=int, default=256)
    args = ap.parse_args()

    if args.datasets is None and glob.glob(os.path.join(args.data_dir, "*.npz")):
        paths = sorted(glob.glob(os.path.join(args.data_dir, "*.npz")))
    else:
        names = args.datasets or DEFAULT_DATASETS
        download(names, args.data_dir)
        paths = [os.path.join(args.data_dir, n + ".npz") for n in names]

    print(f"{'dataset':18s} {'n':>7s} {'d':>5s}   {'AUC-ROC':>15s}   {'AUC-PR':>15s}")
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        (n, d), r, rs, p, ps = evaluate(path, args.m, args.t)
        print(f"{name:18s} {n:7d} {d:5d}   {r:.4f} +- {rs:.4f}   {p:.4f} +- {ps:.4f}")


if __name__ == "__main__":
    main()
