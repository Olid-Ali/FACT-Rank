"""Stage 3: test metrics from stored predictions. All thresholds are selected on the validation split."""
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import read_json
from .data import LABELS
from .engine import best_f1_threshold, decide, sigmoid, table_for, tune_face, tune_words, word_counts
from .metrics import binary_metrics, bootstrap_benchmark, iou_summary, multilabel_metrics, pairwise_iou, token_metrics

METRICS = ["AUC", "EER", "ACC", "mAP", "CF1", "OF1", "IoUmean", "IoU50", "IoU75", "Precision", "Recall", "F1"]


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class Results:
    """Access to the predictions of finished runs. A list of run names denotes their ensemble."""

    def __init__(self, cfg, store):
        self.cfg, self.store, self._tables = cfg, store, {}

    def finished(self, name):
        return os.path.exists(self.cfg.out("runs", name, "done.json"))

    def info(self, name):
        return read_json(self.cfg.out("runs", name, "done.json"))

    def pred(self, name, split, source="detected"):
        names = [name] if isinstance(name, str) else name
        P = [dict(np.load(self.cfg.out("runs", n, f"{split}_{source}.npz"))) for n in names]
        return {k: P[0][k] if k in ("row", "lab", "length") else np.mean([p[k] for p in P], 0) for k in P[0]}

    def table(self, split, source="detected"):
        if (split, source) not in self._tables:
            self._tables[split, source] = table_for(self.cfg, self.store, split, source)
        return self._tables[split, source]


def face_metrics(res, name, source="detected", refine=None):
    """Face grounding on the test split. Boxes distributed with the dataset are used without refinement."""
    refine = source == "detected" if refine is None else refine
    tau = tune_face(res.pred(name, "val"), res.table("val"), refine or source == "released")
    tab = res.table("test", source)
    d = decide(res.pred(name, "test", source), tab, tau, refine)
    overlap = pairwise_iou(tab["boxes"], np.repeat(tab["gt"][:, None], tab["boxes"].shape[1], 1)) * tab["mask"]
    d["localisable"] = tab["fake"] & (overlap.max(1) >= 0.5)       # the manipulated face is among the proposals
    d["correct"] = overlap[np.arange(len(overlap)), d["choice"]] >= 0.5
    m = dict(**iou_summary(d["iou"]), **{f"photo_{k}": v for k, v in binary_metrics(tab["fake"], d["p"], tau).items()},
             face_accuracy=100 * d["correct"][d["localisable"]].mean(), tau=tau)
    return m, d


def text_metrics(res, name):
    """Word grounding and caption-level detection on the test split."""
    p, (gamma, threshold) = res.pred(name, "test"), tune_words(res.pred(name, "val"))
    counts = word_counts(p, gamma, threshold)
    y = res.table("test")["y"][:, 2:].any(1)
    return dict(**token_metrics(*counts.sum(0)), caption_AUC=binary_metrics(y, p["sent"].max(1))["AUC"],
                gamma=gamma, threshold=threshold), counts


def evidence(face, text, mask):
    """Inputs of the late fusion for each pair: logits of a manipulated face, of a swapped and of an edited face, of a
    swapped and of an edited caption, their maximum, and the logit of "at least one expert is right"."""
    logit = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6)) - np.log1p(-np.clip(q, 1e-6, 1 - 1e-6))
    weight = softmax(np.where(mask, face["s"], -1e9))
    kind = softmax(face["type"])[..., 1:]
    kind = (weight[..., None] * kind / kind.sum(-1, keepdims=True).clip(1e-9)).sum(1)              # swapped or edited face
    p_face, p_text = sigmoid(face["margin"]), sigmoid(text["sent"])
    either = 1 - (1 - p_face) * (1 - p_text.max(1))
    X = np.column_stack([face["margin"], logit(p_face[:, None] * kind), text["sent"], logit(either)]).clip(-15, 15)
    return np.column_stack([X, X[:, [0, 3, 4]].max(1)])


class Decision:
    """Late fusion of both experts and all decision thresholds. Everything is fitted on the validation split."""

    def __init__(self, res, face, text):
        pf, pt, tab = res.pred(face, "val"), res.pred(text, "val"), res.table("val")
        X, Y = evidence(pf, pt, tab["mask"]), tab["y"]
        fit = lambda y: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
        self.pair, self.types = fit(Y.any(1)), [fit(Y[:, k]) for k in range(len(LABELS))]
        P = self.fuse(pf, pt, tab["mask"])[1]
        self.type_thresholds = np.array([best_f1_threshold(Y[:, k], P[:, k])[0] for k in range(len(LABELS))])
        self.tau = tune_face(pf, tab)
        self.gamma, self.word_threshold = tune_words(pt)

    def fuse(self, face, text, mask):
        """Probability of a manipulated pair and of each manipulation type."""
        X = evidence(face, text, mask)
        return self.pair.predict_proba(X)[:, 1], np.stack([m.predict_proba(X)[:, 1] for m in self.types], 1)


def full_evaluation(res, face, text):
    """All twelve benchmark metrics of a (face expert, caption expert) combination on the test split."""
    rule, tab = Decision(res, face, text), res.table("test")
    m, d = face_metrics(res, face)
    words, counts = text_metrics(res, text)
    p_pair, P = rule.fuse(res.pred(face, "test"), res.pred(text, "test"), tab["mask"])
    out = dict(**binary_metrics(tab["y"].any(1), p_pair), **multilabel_metrics(tab["y"], P, rule.type_thresholds),
               **{k: m[k] for k in ("IoUmean", "IoU50", "IoU75")}, **{k: words[k] for k in ("Precision", "Recall", "F1")})
    return out, dict(face=m, decision=d, words=words, counts=counts, p_pair=p_pair, p_type=P,
                     type_flag=P >= rule.type_thresholds)


def confidence(res, details, n):
    """Bootstrap distribution of the benchmark metrics, averaged over the given runs."""
    tab = res.table("test")
    runs = [bootstrap_benchmark(tab["y"].any(1), d["p_pair"], tab["y"], d["p_type"], d["type_flag"],
                                d["decision"]["iou"], d["counts"], tab["img"], n) for d in details]
    return {m: np.mean([r[m] for r in runs], 0) for m in METRICS}


def type_metrics(res, d):
    """Average precision, AUC and F1 of each manipulation type; word F1 for the two caption manipulations."""
    Y, rows = res.table("test")["y"], {}
    for k, name in enumerate(LABELS):
        z, y = d["type_flag"][:, k], Y[:, k] == 1
        hit = (z & y).sum()
        rows[name] = dict(n=int(y.sum()), AP=100 * average_precision_score(y, d["p_type"][:, k]),
                          AUC=binary_metrics(y, d["p_type"][:, k])["AUC"], F1=200 * hit / max(z.sum() + y.sum(), 1),
                          word_F1=token_metrics(*d["counts"][y].sum(0))["F1"] if k >= 2 else np.nan)
    return rows
