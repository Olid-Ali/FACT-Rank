"""Evaluation metrics of the DGM4 benchmark and statistical tests."""
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def binary_metrics(y, p, threshold=0.5):
    """AUC, equal error rate and accuracy of the real/fake decision, in percent."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    if y.min() == y.max():
        return dict(AUC=np.nan, EER=np.nan, ACC=100 * np.mean((p > threshold) == y))
    fpr, tpr, _ = roc_curve(y, p)
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    return dict(AUC=100 * roc_auc_score(y, p), EER=100 * eer, ACC=100 * np.mean((p > threshold) == y))


def multilabel_metrics(Y, P, thresholds=0.5):
    """mAP, class-wise F1 (CF1) and overall F1 (OF1) over the four manipulation types."""
    Y, Z = np.asarray(Y).astype(int), np.asarray(P) >= thresholds
    ap = [average_precision_score(Y[:, k], P[:, k]) for k in range(Y.shape[1]) if Y[:, k].any()]
    tp, npred, ngt = (Y * Z).sum(0), np.maximum(Z.sum(0), 1), np.maximum(Y.sum(0), 1)
    op, or_ = tp.sum() / npred.sum(), tp.sum() / ngt.sum()
    cp, cr = np.mean(tp / npred), np.mean(tp / ngt)
    return dict(mAP=100 * np.mean(ap), CF1=100 * 2 * cp * cr / max(cp + cr, 1e-9),
                OF1=100 * 2 * op * or_ / max(op + or_, 1e-9))


def pairwise_iou(a, b):
    """IoU of aligned xyxy boxes."""
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area = lambda x: np.clip(x[..., 2] - x[..., 0], 0, None) * np.clip(x[..., 3] - x[..., 1], 0, None)
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def grounding_iou(pred_box, pred_fake, gt_box, gt_fake):
    """Grounding IoU per image. An authentic image scores 1 if no box is predicted and 0 otherwise; a missed
    manipulation scores 0."""
    iou = pairwise_iou(pred_box, gt_box)
    return np.where(gt_fake, np.where(pred_fake, iou, 0.0), np.where(pred_fake, 0.0, 1.0))


def iou_summary(iou):
    return dict(IoUmean=100 * iou.mean(), IoU50=100 * (iou > 0.5).mean(), IoU75=100 * (iou > 0.75).mean())


def token_metrics(tp, fp, fn):
    """Micro precision, recall and F1 of the manipulated word pieces."""
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(Precision=100 * p, Recall=100 * r, F1=100 * 2 * p * r / max(p + r, 1e-9))


def cluster_bootstrap(values, clusters, n=2000, seed=0):
    """Bootstrap means that resample whole photographs, because some photographs occur with several captions.
    ``values``: (samples,) or (samples, m). Returns an array of shape (n, m)."""
    v = np.asarray(values, float).reshape(len(values), -1)
    _, c = np.unique(clusters, return_inverse=True)
    m = c.max() + 1
    sums = np.stack([np.bincount(c, v[:, j], m) for j in range(v.shape[1])], 1)
    size, rng, out = np.bincount(c, minlength=m), np.random.default_rng(seed), np.empty((n, v.shape[1]))
    for b in range(n):
        w = np.bincount(rng.integers(0, m, m), minlength=m)
        out[b] = (w @ sums) / (w @ size)
    return out


def bootstrap_benchmark(y, p, Y, P, Z, iou, counts, clusters, n=2000, seed=0):
    """Cluster bootstrap over photographs for all twelve benchmark metrics; returns one array of length n per metric.

    y, p     label and probability of the pair-level decision
    Y, P, Z  labels, scores and decisions of the four manipulation types, shape (pairs, 4)
    iou      grounding IoU per pair;  counts  true positives, false positives, false negatives of the word pieces"""
    _, c = np.unique(clusters, return_inverse=True)
    m, rng = c.max() + 1, np.random.default_rng(seed)
    y, Y, Z = np.asarray(y, bool), np.asarray(Y, bool), np.asarray(Z, bool)
    order, orders = np.argsort(-p), [np.argsort(-P[:, k]) for k in range(Y.shape[1])]
    linear = np.column_stack([(p > 0.5) == y, iou, iou > 0.5, iou > 0.75, counts, Y & Z, Z, Y]).astype(float)
    T, out = Y.shape[1], []
    for _ in range(n):
        w = np.bincount(rng.integers(0, m, m), minlength=m)[c].astype(float)
        pos, neg = w[order] * y[order], w[order] * ~y[order]
        tpr, fpr = np.cumsum(pos) / pos.sum(), np.cumsum(neg) / neg.sum()
        cross = np.argmax(fpr >= 1 - tpr)
        ap = []
        for k, o in enumerate(orders):
            hit = w[o] * Y[o, k]
            ap.append((hit * np.cumsum(hit) / np.maximum(np.cumsum(w[o]), 1e-9)).sum() / max(hit.sum(), 1e-9))
        total = w @ linear
        acc, i, i50, i75 = total[:4] / w.sum()
        tp, pred, truth = np.split(total[7:], [T, 2 * T])
        f1 = lambda a, b: 2 * a * b / max(a + b, 1e-9)
        cf1 = f1(np.mean(tp / np.maximum(pred, 1)), np.mean(tp / np.maximum(truth, 1)))
        of1 = f1(tp.sum() / max(pred.sum(), 1), tp.sum() / max(truth.sum(), 1))
        words = token_metrics(*total[4:7])
        out.append([100 * (neg * tpr).sum() / neg.sum(), 50 * (fpr[cross] + 1 - tpr[cross]), 100 * acc, 100 * np.mean(ap),
                    100 * cf1, 100 * of1, 100 * i, 100 * i50, 100 * i75, words["Precision"], words["Recall"], words["F1"]])
    names = ("AUC", "EER", "ACC", "mAP", "CF1", "OF1", "IoUmean", "IoU50", "IoU75", "Precision", "Recall", "F1")
    return dict(zip(names, np.array(out).T))


def holm(p):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, float)
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return adj
