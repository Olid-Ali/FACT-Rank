"""Stage 1: face detection and frozen CLIP features. The images are divided between the GPUs."""
import os
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import common as C
from .data import SPLITS, ImageReader, Proposals, crop_square, prepare
from .models import ClipFeatures, load_clip


class _Images(Dataset):
    """Decoded images for detection, padded to a common size inside each batch."""

    def __init__(self, cfg, store, ids):
        self.read, self.ids, self.side = ImageReader(store["archives"], store["index"]), ids, cfg.DET_MAX_SIDE

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, j):
        img, ok = self.read(self.ids[j])
        small, (w, h, f, _) = detector_input([img], self.side)[0]
        return small, (w, h, f, ok)

    @staticmethod
    def collate(items):
        H, W = max(i.shape[0] for i, _ in items), max(i.shape[1] for i, _ in items)
        out = np.full((len(items), max(H, 48), max(W, 48), 3), 127, np.uint8)
        for k, (i, _) in enumerate(items):
            out[k, :i.shape[0], :i.shape[1]] = i
        return torch.from_numpy(out), np.array([m for _, m in items], np.float32)


class _Crops(Dataset):
    """224 x 224 views for CLIP: the whole photo and each proposed face."""

    def __init__(self, cfg, store, ids, prop, with_global):
        self.cfg, self.ids, self.prop, self.g = cfg, ids, prop, with_global
        self.read = ImageReader(store["archives"], store["index"])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, j):
        i = int(self.ids[j])
        img, _ = self.read(i)
        rows = self.prop.rows(i)
        views = [cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)] if self.g else []
        views += [crop_square(img, b, self.cfg.CLIP_CONTEXT, 224) for b in self.prop.boxes[rows]]
        return i, rows.start, np.stack(views) if views else np.zeros((0, 224, 224, 3), np.uint8)

    @staticmethod
    def collate(items):
        x = np.concatenate([v for _, _, v in items]).transpose(0, 3, 1, 2)
        return torch.from_numpy(x.copy()), [(i, s, len(v)) for i, s, v in items]


def _loader(cfg, ds, bs):
    w = cfg.NUM_WORKERS
    return DataLoader(ds, bs, num_workers=w, collate_fn=ds.collate, pin_memory=torch.cuda.is_available(),
                      prefetch_factor=cfg.PREFETCH if w else None)


def _progress(tag, k, n, t0):
    if k % max(n // 5, 1) == 0 or k == n:
        rate = k / max(time.time() - t0, 1e-6)
        C.log(f"  [{tag}] batch {k:,}/{n:,} | {rate:.1f} batches/s per GPU | {(n - k) / max(rate, 1e-6) / 60:.1f} min left")


def _simulated_detector(store):
    """Detector of the software test: the synthetic images contain no faces, so annotated boxes are perturbed."""
    known = {}
    for sp in SPLITS:
        for i, b in zip(store["frames"][sp].img, store["frames"][sp].released):
            known[int(i)] = np.array(b, np.float32)

    def run(ids):
        rng, out = np.random.default_rng(int(ids[0])), []
        for i in ids:
            b = known[int(i)]
            b = b[rng.random(len(b)) > 0.03]
            side = np.stack([b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]] * 2, 1)
            out.append((b + side * rng.normal(0.03, 0.02, b.shape), rng.uniform(0.7, 1, len(b))))
        return out
    return run


def load_mtcnn(cfg, dev):
    """The detector weights ship inside the pip package in the pre-1.6 PyTorch format, which recent versions
    refuse to open with ``weights_only=True``; this trusted local file is therefore loaded with it disabled."""
    from unittest import mock

    from facenet_pytorch import MTCNN
    original = torch.load
    with mock.patch("torch.load", lambda *a, **k: original(*a, **{**k, "weights_only": False})):
        return MTCNN(keep_all=True, device=dev, thresholds=cfg.MTCNN_THRESHOLDS, min_face_size=cfg.MTCNN_MIN_FACE)


@torch.no_grad()
def apply_mtcnn(net, x):
    """Boxes and confidences for a batch of images of equal size (uint8, NHWC)."""
    try:
        boxes, prob = net.detect(x)
    except (RuntimeError, ValueError, IndexError):             # raised if no candidate is found in the whole batch
        if len(x) > 1:
            return [apply_mtcnn(net, one[None])[0] for one in x]
        boxes, prob = [None], [None]
    return [(np.zeros((0, 4), np.float32), np.zeros(0, np.float32)) if b is None or len(b) == 0 else
            (np.asarray(b, np.float32), np.asarray(p, np.float32)) for b, p in zip(boxes, prob)]


def to_proposals(cfg, b, p, w, h, f):
    """Convert detections to at most K proposals in the coordinates of the original image of size w x h.
    ``f`` is the scale used for detection. Without a detection, one central box with confidence 0 is returned."""
    b, p = np.asarray(b, np.float32).reshape(-1, 4) / f, np.asarray(p, np.float32)
    b[:, 0::2], b[:, 1::2] = b[:, 0::2].clip(0, w), b[:, 1::2].clip(0, h)
    good = (b[:, 2] - b[:, 0] >= 4) & (b[:, 3] - b[:, 1] >= 4)
    b, p = b[good], p[good]
    keep = np.sort(np.argsort(-p)[:cfg.K])
    if not len(keep):
        return np.array([[w * .25, h * .1, w * .75, h * .8]], np.float32), np.zeros(1, np.float32), 0
    return b[keep], p[keep], len(keep)


def detector_input(images, side):
    """Resize images to the detection size and pad them to a common shape."""
    items = []
    for img in images:
        h, w = img.shape[:2]
        f = min(1.0, side / max(h, w))
        items.append((cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else img,
                      (w, h, f, True)))
    return items


def detect(cfg, store):
    """Detect faces in all images with MTCNN (Zhang et al., 2016)."""
    final = cfg.out("proposals", "detected.npz")
    if os.path.exists(final):
        return C.log("Face detections found - skipped")
    ids = np.arange(len(store["images"]))[C.rank()::C.world()]
    dev, t0, res = C.device(), time.time(), []
    loader = _loader(cfg, _Images(cfg, store, ids), cfg.DET_BS)
    if cfg.SMOKE_TEST:
        fake = _simulated_detector(store)
    else:
        net = load_mtcnn(cfg, dev)
    pos = 0
    for k, (x, meta) in enumerate(loader):
        chunk = ids[pos:pos + len(x)]
        pos += len(x)
        if cfg.SMOKE_TEST:
            found = fake(chunk)
        else:
            found = apply_mtcnn(net, x.to(dev, non_blocking=True))
        for i, (w, h, f, ok), (b, p) in zip(chunk, meta, found):
            b, p, detected = to_proposals(cfg, b, p, w, h, f)
            res.append((int(i), b, p, (w, h), detected, ok))
        _progress("detect", k + 1, len(loader), t0)
    part = dict(i=np.array([r[0] for r in res]), n=np.array([len(r[1]) for r in res]),
                boxes=np.concatenate([r[1] for r in res]), scores=np.concatenate([r[2] for r in res]),
                wh=np.array([r[3] for r in res], np.float32), det=np.array([r[4] for r in res]),
                ok=np.array([r[5] for r in res], bool))
    np.savez(cfg.work(f"det_{C.rank()}.npz"), **part)
    C.barrier()
    if C.is_main():
        P = [dict(np.load(cfg.work(f"det_{r}.npz"))) for r in range(C.world())]
        N = len(store["images"])
        n, wh, det, ok = np.zeros(N, np.int64), np.zeros((N, 2), np.float32), np.zeros(N, np.int64), np.zeros(N, bool)
        for q in P:
            n[q["i"]], wh[q["i"]], det[q["i"]], ok[q["i"]] = q["n"], q["wh"], q["det"], q["ok"]
        off = np.concatenate([[0], np.cumsum(n)])
        boxes, scores = np.zeros((off[-1], 4), np.float32), np.zeros(off[-1], np.float32)
        for q in P:
            o = np.concatenate([[0], np.cumsum(q["n"])])
            for j, i in enumerate(q["i"]):
                boxes[off[i]:off[i + 1]], scores[off[i]:off[i + 1]] = q["boxes"][o[j]:o[j + 1]], q["scores"][o[j]:o[j + 1]]
        np.savez_compressed(final, offsets=off, boxes=boxes, scores=scores, wh=wh, detected=det, readable=ok)
        # Face boxes distributed with the test split (used only for the reference-proposal analysis)
        te, rel = store["frames"]["test"], [np.zeros((0, 4), np.float32)] * N
        for i, b in zip(te.img, te.released):
            rel[i] = np.array(b[:cfg.K] or [[wh[i][0] * .25, wh[i][1] * .1, wh[i][0] * .75, wh[i][1] * .8]], np.float32)
        ro = np.concatenate([[0], np.cumsum([len(b) for b in rel])])
        np.savez_compressed(cfg.out("proposals", "released.npz"), offsets=ro, boxes=np.concatenate(rel),
                            scores=np.ones(ro[-1], np.float32), wh=wh)
        C.log(f"Detected {int(det.sum()):,} faces in {N:,} images; unreadable images: {int((~ok).sum())}; "
              f"images without a detection: {int((det == 0).sum()):,}; {(time.time() - t0) / 60:.1f} min")
    C.barrier()


def _create(path, shape):
    np.lib.format.open_memmap(path, "w+", np.float16, shape).flush()


def face_cache(cfg, store):
    """Embeddings of photographs and faces (CLIP ViT-B/16, half precision)."""
    if os.path.exists(cfg.work("clip", "FACES")):
        return
    model, _ = load_clip(cfg, cfg.CLIP_NAME)
    dev, dim, N = C.device(), model.config.projection_dim, len(store["images"])
    enc = ClipFeatures(model).to(dev)
    for source in ("detected", "released"):
        prop, main = Proposals(cfg, source), source == "detected"
        C.barrier()                                           # all ranks have opened the proposals before files are created
        path, glob_path = cfg.work("clip", f"{source}_face.npy"), cfg.work("clip", "global.npy")
        if C.is_main():
            _create(path, (int(prop.offsets[-1]), dim))
            if main:
                _create(glob_path, (N, dim))
        C.barrier()
        out, g = np.load(path, mmap_mode="r+"), np.load(glob_path, mmap_mode="r+")
        ids = np.arange(N) if main else np.flatnonzero(np.diff(prop.offsets) > 0)
        loader, t0 = _loader(cfg, _Crops(cfg, store, ids[C.rank()::C.world()], prop, main), cfg.CLIP_BS), time.time()
        for k, (x, meta) in enumerate(loader):
            with C.autocast():
                e = enc.image(x.to(dev, non_blocking=True))[0].cpu().numpy().astype(np.float16)
            at = 0
            for i, start, n in meta:                          # ranks write disjoint rows
                if main:
                    g[i] = e[at]
                out[start:start + n - main] = e[at + main:at + n]
                at += n
            _progress(f"faces, {source}", k + 1, len(loader), t0)
        out.flush(); g.flush()
        C.barrier()
    if C.is_main():
        open(cfg.work("clip", "FACES"), "w").close()
    C.barrier()


def scene_cache(cfg, store):
    """Embeddings of photographs, image regions and captions (CLIP ViT-L/14, half precision)."""
    if os.path.exists(cfg.work("clip", "SCENES")):
        return
    model, _ = load_clip(cfg, cfg.SCENE_NAME)
    dev, N, G = C.device(), len(store["images"]), cfg.PATCH_GRID
    paths = cfg.work("clip", "scene.npy"), cfg.work("clip", "region.npy")
    if C.is_main():
        _create(paths[0], (N, model.config.projection_dim))
        _create(paths[1], (N, G * G, model.config.vision_config.hidden_size))
    C.barrier()
    enc, (scene, region) = ClipFeatures(model).to(dev), (np.load(f, mmap_mode="r+") for f in paths)
    empty = Proposals(cfg, "detected")
    empty.offsets = np.zeros(N + 1, np.int64)                 # photographs only, no face crops
    loader, t0 = _loader(cfg, _Crops(cfg, store, np.arange(N)[C.rank()::C.world()], empty, True), cfg.CLIP_BS), time.time()
    for k, (x, meta) in enumerate(loader):
        with C.autocast():
            e, tokens = enc.image(x.to(dev, non_blocking=True))
        pooled = torch.nn.functional.adaptive_avg_pool2d(tokens, G).flatten(2).transpose(1, 2)
        ids = [i for i, _, _ in meta]
        scene[ids], region[ids] = e.cpu().numpy().astype(np.float16), pooled.cpu().numpy().astype(np.float16)
        _progress("scenes", k + 1, len(loader), t0)
    scene.flush(); region.flush()
    C.barrier()
    if C.is_main():
        tokens = clip_tokens(cfg, store)
        for sp in SPLITS:
            t, rows = tokens[sp], []
            for a in range(0, len(t["ids"]), 512):
                n = torch.from_numpy(t["len"][a:a + 512]).to(dev)
                ids = torch.from_numpy(t["ids"][a:a + 512, :int(n.max())].astype(np.int64)).to(dev)
                att = (torch.arange(ids.shape[1], device=dev)[None] < n[:, None]).long()
                with C.autocast():
                    rows.append(enc.text(ids, att).cpu().numpy().astype(np.float16))
            np.save(cfg.work("clip", f"text_{sp}.npy"), np.concatenate(rows))
        open(cfg.work("clip", "SCENES"), "w").close()
    C.barrier()


# --------------------------------------------------------------------------------------------- tokenisation
def clip_tokens(cfg, store):
    path = cfg.work("clip", "tokens.npz")
    if not os.path.exists(path):
        _, tok = load_clip(cfg, cfg.SCENE_NAME)
        out = {}
        for sp in SPLITS:
            seq = tok(store["frames"][sp].text.tolist())
            ids = np.zeros((len(seq), max(map(len, seq))), np.int32)
            for k, s in enumerate(seq):
                ids[k, :len(s)] = s
            out[f"{sp}_ids"], out[f"{sp}_len"] = ids, np.array([len(s) for s in seq])
        np.savez(path, **out)
    z = np.load(path)
    return {sp: dict(ids=z[f"{sp}_ids"], len=z[f"{sp}_len"]) for sp in SPLITS}


def word_piece_tokenizer(cfg):
    """BERT uncased word pieces (shared by BERT and ELECTRA)."""
    if not cfg.SMOKE_TEST:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(cfg.TEXT_NAME)
    from tokenizers import BertWordPieceTokenizer
    from transformers import PreTrainedTokenizerFast
    chars = "abcdefghijklmnopqrstuvwxyz0123456789"
    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list(chars) + ["##" + c for c in chars])}
    return PreTrainedTokenizerFast(tokenizer_object=BertWordPieceTokenizer(vocab)._tokenizer, pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]", unk_token="[UNK]")


def caption_tokens(cfg, store):
    """Word pieces and labels under the DGM4 convention: [SEP] is dropped, [CLS] is not scored, and a piece is
    manipulated if ``fake_text_pos`` contains the word to which it belongs."""
    import pickle
    path = cfg.work("caption_tokens.pkl")
    if not os.path.exists(path):
        tok, out = word_piece_tokenizer(cfg), {}
        for sp in SPLITS:
            df = store["frames"][sp]
            enc = tok(df.caption.tolist(), max_length=128, truncation=True)
            ids, lab, word = [], [], []
            for k, words in enumerate(df.words):
                bad = {w for w in words if w < cfg.MAX_WORDS}
                wid = enc.word_ids(k)[:-1]
                ids.append(np.array(enc["input_ids"][k][:-1], np.int64))
                lab.append(np.array([-100] + [int(w in bad) for w in wid[1:]], np.int64))
                word.append(np.array([-1] + wid[1:], np.int64))
            out[sp] = dict(ids=ids, lab=lab, wid=word)       # wid: index of the word to which each piece belongs
        with open(path + ".tmp", "wb") as f:
            pickle.dump(out, f)
        os.replace(path + ".tmp", path)
    with open(path, "rb") as f:
        return pickle.load(f)


def run(cfg):
    if C.is_main():
        prepare(cfg)
    C.barrier()
    store = prepare(cfg)
    detect(cfg, store)
    face_cache(cfg, store)
    scene_cache(cfg, store)
    if C.is_main():
        clip_tokens(cfg, store)
        caption_tokens(cfg, store)
    C.barrier()
