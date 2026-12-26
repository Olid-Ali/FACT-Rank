"""Offline numerical checks for the FACT-Rank review release."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"


# Metric functions copied from the archived engine.py and metrics.py.

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def best_f1_threshold(y, p):
    order = np.argsort(-p)
    f1 = 2 * np.cumsum(y[order]) / (np.arange(1, len(p) + 1) + max(y.sum(), 1))
    return float(p[order][f1.argmax()]), float(f1.max())


def word_probability(pred, gamma):
    """Word evidence weighted by the caption-level probability: p_word * p_caption ** gamma."""
    return pred["prob"] * np.repeat(sigmoid(pred["sent"]).max(1), pred["length"]) ** gamma


def tune_words(pred):
    """Exponent gamma and threshold with maximal F1 on the validation split."""
    y = (pred["lab"] == 1).astype(int)
    options = []
    for gamma in (0.0, 0.25, 0.5, 1.0, 2.0):
        threshold, f1 = best_f1_threshold(y, word_probability(pred, gamma))
        options.append((f1, gamma, threshold))
    return max(options)[1:]


def word_counts(pred, gamma, threshold):
    """True positives, false positives and false negatives of every caption, shape (captions, 3)."""
    z, y = word_probability(pred, gamma) >= threshold, pred["lab"] == 1
    n = len(pred["length"])
    caption = np.repeat(np.arange(n), pred["length"])
    return np.stack([np.bincount(caption, c, n) for c in (z & y, z & ~y, ~z & y)], 1)


def iou_summary(iou):
    return dict(IoUmean=100 * iou.mean(), IoU50=100 * (iou > 0.5).mean(), IoU75=100 * (iou > 0.75).mean())


def token_metrics(tp, fp, fn):
    """Micro precision, recall and F1 of the manipulated word pieces."""
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(Precision=100 * p, Recall=100 * r, F1=100 * 2 * p * r / max(p + r, 1e-9))


def table(filename):
    with (R / "tables" / filename).open(newline="", encoding="utf8") as handle:
        return read_rows(csv.reader(handle))


def read_rows(rows):
    header = next(rows)[1:]
    return {key: dict(zip(header, values)) for key, *values in rows}


def compare(label, value, expected):
    if abs(float(expected) - value) <= 0.005001:
        return
    raise ValueError(f"{label}: {value} differs from {expected}")


def predictions(seeds, split):
    records = []
    for seed in seeds:
        with np.load(R / "runs" / f"text_s{seed}" / f"{split}_detected.npz",
                     allow_pickle=False) as data:
            records.append(dict(data))
    result = records[0].copy()
    for key in ("row", "lab", "length"):
        if any(not np.array_equal(result[key], d[key]) for d in records):
            raise ValueError(f"Unaligned {split} arrays for {key}")
    for key in ("sent", "prob"):
        result[key] = np.mean([d[key] for d in records], axis=0)
    return result


def main():
    summary = json.loads((R / "summary.json").read_text())
    for name, expected in summary["source_sha256"].items():
        path = ROOT / "code" / "factrank" / name
        if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Source mismatch in {name}")
    print("Source hashes match the archived run.")
    results = table("Table5_results.csv")
    single = table("S3_results_per_seed.csv")
    seeds = list(single)
    for metric, row in results.items():
        scores = [float(s[metric]) for s in single.values()]
        compare(metric, mean(scores), row["single_mean"])
        compare(metric, stdev(scores), row["single_sd"])
    print("All single-model means and standard deviations match Table 5.")
    for group in [[s] for s in seeds] + [seeds]:
        params = tune_words(predictions(group, "val"))
        counts = word_counts(predictions(group, "test"), *params)
        scores = token_metrics(*counts.sum(axis=0))
        for key, score in scores.items():
            expected = single[group[0]][key] if len(group) == 1 else results[key]["ensemble"]
            compare(key, score, expected)
        print(f"Seeds {group}: verified word-piece F1 = {scores['F1']:.2f}")
    rows = table("Table12_robustness.csv")
    with np.load(R / "robustness.npz", allow_pickle=False) as data:
        for key in data.files:
            label = {"none": "unchanged", "jpeg": "JPEG compression",
                     "grey": "grey scale"}.get(key, key)
            x = data[key]
            scores = iou_summary(x[:, 4])
            scores["word_F1"] = token_metrics(*x[:, 5:].sum(axis=0))["F1"]
            for metric, score in scores.items():
                compare(label + " " + metric, score, rows[label][metric])
            print(f"{label}: verified {len(x)} pairs, IoU50 = {scores['IoU50']:.2f}")
    print("All selected checks passed.")


if __name__ == "__main__":
    main()
