"""Data access: archives, records, labels, augmentation and PyTorch datasets.

Archives are not extracted. Each member is addressed by its byte offset, so that a worker reads one JPEG with a
single ``os.pread`` call and the operating system keeps the archives in the page cache.
"""
import json
import os
import pickle
import re
import struct
import zipfile
import zlib
from collections import Counter, defaultdict

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

cv2.setNumThreads(0)                   # parallelism comes from the DataLoader workers
SPLITS = ("train", "val", "test")
LABELS = ("face_swap", "face_attribute", "text_swap", "text_attribute")      # order of the official code


# ------------------------------------------------------------------------------------------------- files
def fetch(cfg, rel):
    """Path of a repository file: local copy if available, otherwise a (cached) Hub download."""
    for root in filter(None, [cfg.DATA_ROOT, os.path.join(cfg.DATA_ROOT, "DGM4") if cfg.DATA_ROOT else ""]):
        if os.path.exists(os.path.join(root, rel)):
            return os.path.join(root, rel)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(cfg.HF_REPO, rel, repo_type="dataset", local_dir=cfg.work("hub", "x")[:-2],
                           token=os.environ.get("HF_TOKEN") or None)


def strip_root(path):
    path = path.strip("/")
    return path[5:] if path.startswith("DGM4/") else path


def build_index(cfg, wanted):
    """Map each wanted image path to (archive, header offset, compressed size, method)."""
    archives, table = [], {}
    for rel in cfg.ARCHIVES:
        path, group = fetch(cfg, rel), rel.split("/")[0]
        stem = os.path.splitext(os.path.basename(rel))[0]
        with zipfile.ZipFile(path) as zf:
            for m in zf.infolist():
                parts = m.filename.strip("/").split("/")
                if m.is_dir():
                    continue
                inner = parts[parts.index(stem):] if stem in parts else [stem] + parts
                table[f"{group}/{'/'.join(inner)}"] = (len(archives), m.header_offset, m.compress_size, m.compress_type)
        archives.append(path)
    index = [table.get(strip_root(p), (-1, 0, 0, 0)) for p in wanted]
    return archives, np.array(index, np.int64)


class ImageReader:
    """Random access to JPEGs inside the archives. File descriptors are opened lazily in each worker."""

    def __init__(self, archives, index):
        self.archives, self.index, self.fds, self.pid = archives, index, {}, None

    def __call__(self, i):
        """Return (RGB uint8 image, readable flag)."""
        try:
            a, off, size, method = (int(v) for v in self.index[i])
            if a < 0:
                raise FileNotFoundError
            if self.pid != os.getpid():
                self.fds, self.pid = {}, os.getpid()
            if a not in self.fds:
                self.fds[a] = os.open(self.archives[a], os.O_RDONLY)
            # local header: 30 fixed bytes + file name + extra field, then the data
            buf = os.pread(self.fds[a], 30 + 1024 + size, off)
            n, m = struct.unpack("<HH", buf[26:30])
            raw = buf[30 + n + m: 30 + n + m + size]
            raw = zlib.decompress(raw, -15) if method == zipfile.ZIP_DEFLATED else raw
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), True
        except Exception:                # unreadable images are counted by the detection stage
            return np.full((256, 256, 3), 127, np.uint8), False


# ----------------------------------------------------------------------------------------------- records
def clean_caption(text, max_words):
    """Caption normalisation of the official DGM4 code. ``fake_text_pos`` indexes the words of its output."""
    t = re.sub(r"([,.'!?\"()*#:;~])", "", text.lower()).replace("-", " ").replace("/", " ")
    t = re.sub(r"\s{2,}", " ", t.replace("<person>", "person")).rstrip("\n").strip(" ")
    words = t.split(" ")
    return " ".join(words[:max_words]) if len(words) > max_words else t


def valid_box(b):
    return isinstance(b, (list, tuple)) and len(b) == 4 and b[2] > b[0] and b[3] > b[1]


def load_records(cfg):
    """Read the metadata of the official splits. Exact duplicates (same image, caption and label) are removed
    from the training split; validation and test splits are used as released."""
    frames, log = {}, []
    for sp in SPLITS:
        with open(fetch(cfg, f"metadata/{sp}.json")) as f:
            meta = json.load(f)
        rows = []
        for r in meta:
            tags = set(r["fake_cls"].split("&"))
            y = [int(t in tags) for t in LABELS]
            face_fake = bool(y[0] or y[1])
            group, source = strip_root(r["image"]).split("/")[:2]
            # the official loader truncates ground-truth coordinates to integers
            gt = [float(int(v)) for v in r["fake_image_box"]] if face_fake and valid_box(r["fake_image_box"]) else None
            rows.append(dict(id=str(r["id"]), image=r["image"], text=r["text"], fake_cls=r["fake_cls"], y=y,
                             face_fake=face_fake, text_fake=bool(y[2] or y[3]), pair_fake=r["fake_cls"] != "orig",
                             gt=gt, words=list(r.get("fake_text_pos") or []),
                             released=[list(map(float, b)) for b in (r.get("mtcnn_boxes") or []) if valid_box(b)],
                             generator=source if group == "manipulation" else "none"))
        df = pd.DataFrame(rows)
        n = len(df)
        if sp == "train":
            df = df.drop_duplicates(["image", "text", "fake_cls"]).reset_index(drop=True)
        log.append(dict(split=sp, released=n, used=len(df), exact_duplicates_removed=n - len(df)))
        df["caption"] = [clean_caption(t, cfg.MAX_WORDS) for t in df.text]
        frames[sp] = df
    return frames, pd.DataFrame(log)


def prepare(cfg):
    """Create the record table and the image index once; later stages just load them."""
    path = cfg.work("records.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    frames, summary = load_records(cfg)
    images = sorted(set().union(*[set(frames[s].image) for s in SPLITS]))
    lookup = {p: i for i, p in enumerate(images)}
    for sp in SPLITS:
        frames[sp]["img"] = frames[sp].image.map(lookup).astype(np.int64)
    ids = sorted(set().union(*[set(frames[s].id) for s in SPLITS]))       # news-item identifier -> integer code
    code = {v: i for i, v in enumerate(ids)}
    for sp in SPLITS:
        frames[sp]["group"] = frames[sp].id.map(code).astype(np.int64)
    archives, index = build_index(cfg, images)
    obj = dict(frames=frames, summary=summary, images=images, archives=archives, index=index)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(obj, f)
    os.replace(path + ".tmp", path)
    return obj


# --------------------------------------------------------------------------------------------- proposals
class Proposals:
    """Ragged storage of face boxes: image i owns rows offsets[i]:offsets[i+1]."""

    def __init__(self, cfg, source):
        z = np.load(cfg.out("proposals", f"{source}.npz"))
        self.offsets, self.boxes, self.scores, self.wh = z["offsets"], z["boxes"], z["scores"], z["wh"]
        feat = cfg.work("clip", f"{source}_face.npy")
        self.feat = np.load(feat, mmap_mode="r") if os.path.exists(feat) else None

    def rows(self, i):
        return slice(int(self.offsets[i]), int(self.offsets[i + 1]))


def iou_one_many(g, b):
    """IoU of one xyxy box with many."""
    ix = np.clip(np.minimum(g[2], b[:, 2]) - np.maximum(g[0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(g[3], b[:, 3]) - np.maximum(g[1], b[:, 1]), 0, None)
    inter = ix * iy
    union = (g[2] - g[0]) * (g[3] - g[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(union, 1e-9)


def crop_square(img, box, context, size):
    """Crop ``box`` enlarged by ``context`` and resample to size x size (border replicated outside the image)."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    w, h = max((box[2] - box[0]) * context, 2.0), max((box[3] - box[1]) * context, 2.0)
    sx, sy = w / size, h / size
    M = np.array([[sx, 0, cx - w / 2 + sx / 2 - 0.5], [0, sy, cy - h / 2 + sy / 2 - 0.5]], np.float32)
    if max(sx, sy) > 1.5:                 # area averaging avoids aliasing when a large face is reduced
        x0, y0 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
        x1, y1 = int(min(img.shape[1], np.ceil(cx + w / 2))), int(min(img.shape[0], np.ceil(cy + h / 2)))
        if x1 - x0 > 1 and y1 - y0 > 1 and x0 >= 0:
            pad = (int(max(0, y0 - (cy - h / 2))), int(max(0, cy + h / 2 - y1)),
                   int(max(0, x0 - (cx - w / 2))), int(max(0, cx + w / 2 - x1)))
            patch = cv2.copyMakeBorder(img[y0:y1, x0:x1], *pad, cv2.BORDER_REPLICATE)
            return cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def geometry(boxes, scores, wh):
    """Position, size, size rank and detection confidence of each face (used only for the shortcut analysis)."""
    W, H = max(float(wh[0]), 1.0), max(float(wh[1]), 1.0)
    n = len(boxes)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / (W * H)
    order = np.argsort(np.argsort(-area))
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / (2 * W), (boxes[:, 1] + boxes[:, 3]) / (2 * H)
    return np.stack([cx, cy, np.log(area + 1e-6), order, area / area.max(), np.hypot(cx - 0.5, cy - 0.5),
                     np.full(n, n), scores], 1).astype(np.float32)


def box_to_delta(p, g):
    """R-CNN box parameterisation of target ``g`` relative to proposal ``p``."""
    pw, ph, gw, gh = p[2] - p[0], p[3] - p[1], g[2] - g[0], g[3] - g[1]
    return np.array([((g[0] + g[2]) - (p[0] + p[2])) / (2 * pw), ((g[1] + g[3]) - (p[1] + p[3])) / (2 * ph),
                     np.log(gw / pw), np.log(gh / ph)], np.float32)


def apply_delta(p, d, wh=None):
    """Inverse of :func:`box_to_delta` for arrays of boxes; optionally clipped to the image."""
    p, d = np.asarray(p, np.float32), np.asarray(d, np.float32)
    w, h = p[..., 2] - p[..., 0], p[..., 3] - p[..., 1]
    cx, cy = (p[..., 0] + p[..., 2]) / 2 + d[..., 0] * w, (p[..., 1] + p[..., 3]) / 2 + d[..., 1] * h
    w, h = w * np.exp(np.clip(d[..., 2], -1, 1)), h * np.exp(np.clip(d[..., 3], -1, 1))
    out = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
    if wh is not None:
        out[..., 0::2] = np.clip(out[..., 0::2], 0, wh[..., 0:1])
        out[..., 1::2] = np.clip(out[..., 1::2], 0, wh[..., 1:2])
    return out


# ------------------------------------------------------------------------------------- image corruptions
CORRUPTIONS = ("noise", "blur", "jpeg", "grey")


def corrupt(img, kind, seed=0):
    """Image corruption of the robustness experiment; an empty ``kind`` returns the photograph unchanged."""
    if kind == "noise":                          # Gaussian sensor noise, standard deviation 15
        return np.clip(img + np.random.default_rng(seed).normal(0, 15, img.shape), 0, 255).astype(np.uint8)
    if kind == "blur":                           # Gaussian blur, standard deviation 1.5 pixels
        return cv2.GaussianBlur(img, (0, 0), 1.5)
    if kind == "jpeg":                           # JPEG compression, quality 40
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], cv2.IMREAD_COLOR)
    if kind == "grey":
        return np.repeat(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)[..., None], 3, 2)
    return img


# ---------------------------------------------------------------------------------------------- sampling
class SourceBatchSampler(Sampler):
    """Distributed batches that keep all versions of a news item together.

    In DGM4, an authentic photograph-caption pair and its manipulated versions share one identifier. Placing them
    in the same batch provides content-matched counterexamples: the scene is identical and only the manipulation
    differs. With ``paired=False`` the sampler draws ordinary random batches."""

    def __init__(self, groups, batch, rank, world, seed, paired=True):
        self.batch, self.rank, self.world, self.seed, self.epoch = batch, rank, world, seed, 0
        groups = np.asarray(groups) if paired else np.arange(len(groups))
        order = np.argsort(groups, kind="stable")
        cuts = np.flatnonzero(np.diff(groups[order])) + 1
        self.members = np.split(order, cuts)
        self.total = len(groups) // batch // world * world

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.total // self.world

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        rows = np.concatenate([self.members[g] for g in rng.permutation(len(self.members))])
        for k in rng.permutation(self.total)[self.rank::self.world]:
            yield rows[k * self.batch:(k + 1) * self.batch].tolist()


# ---------------------------------------------------------------------------------------------- datasets
class FaceSetDataset(Dataset):
    """One item is a photograph with all its face proposals (input of the face expert)."""

    def __init__(self, cfg, store, split, source="detected", rows=None, train=False, pixels=True, flip=False):
        self.cfg, self.train, self.pixels, self.flip = cfg, train, pixels, flip
        d = store["frames"][split]
        self.read = ImageReader(store["archives"], store["index"])
        self.prop = Proposals(cfg, source)
        self.glob = np.load(cfg.work("clip", "global.npy"), mmap_mode="r")
        self.rows = np.arange(len(d)) if rows is None else np.asarray(rows)
        self.img, self.gt = d["img"].values, d["gt"].values
        self.y = np.array(d["y"].tolist(), np.int64)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, j):
        c, r = self.cfg, int(self.rows[j])
        i = int(self.img[r])
        rows = self.prop.rows(i)
        boxes = self.prop.boxes[rows].astype(np.float32)
        n, fake = len(boxes), bool(self.y[r, 0] or self.y[r, 1])

        # Target: index of the manipulated face, K (NULL) for an authentic photograph, -100 if it was not detected
        target = c.K
        if fake:
            iou = iou_one_many(self.gt[r], boxes) if self.gt[r] is not None else np.zeros(n)
            target = int(iou.argmax()) if iou.max() >= c.MATCH_IOU else -100

        flip = np.random.rand() < 0.5 if self.train else self.flip
        if self.train and c.BOX_JITTER:
            side = np.stack([boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]] * 2, 1)
            boxes = boxes + side * np.random.uniform(-c.BOX_JITTER, c.BOX_JITTER, boxes.shape).astype(np.float32)
        delta, has_delta = np.zeros(4, np.float32), 0.0
        if 0 <= target < c.K:
            delta, has_delta = box_to_delta(boxes[target], self.gt[r]), 1.0
            if flip:
                delta[0] = -delta[0]

        crops = np.zeros((n, c.CROP, c.CROP, 3), np.uint8)
        if self.pixels:
            img, _ = self.read(i)
            for k in range(n):
                crops[k] = crop_square(img, boxes[k], c.CONTEXT, c.CROP)
            if flip:
                crops = crops[:, :, ::-1]
            if self.train and np.random.rand() < 0.25:        # random erasing on one face
                k, s = np.random.randint(n), np.random.randint(c.CROP // 8, c.CROP // 3)
                u, v = np.random.randint(0, c.CROP - s, 2)
                crops = crops.copy()
                crops[k, u:u + s, v:v + s] = np.random.randint(0, 255)
        # Per-face type: 0 authentic, 1 swapped, 2 attribute edited, -100 unknown
        ftype = np.zeros(n, np.int64)
        if fake:
            ftype[:] = -100 if target == -100 else 0
            if target >= 0:
                ftype[target] = 1 if self.y[r, 0] else 2
        side = np.log(np.maximum(boxes[:, 2:] - boxes[:, :2], 1.0)) / 5.0
        return dict(row=r, n=n, crops=crops.transpose(0, 3, 1, 2).copy(), side=side.astype(np.float32),
                    face=np.asarray(self.prop.feat[rows], np.float32), glob=np.asarray(self.glob[i], np.float32),
                    target=target, fake=float(fake), ftype=ftype, delta=delta, has_delta=has_delta)

    def collate(self, items):
        """Pad face sets to K slots. Crops remain packed, so the CNN never processes empty slots."""
        B, K = len(items), self.cfg.K
        out = dict(crops=torch.from_numpy(np.concatenate([x["crops"] for x in items])),
                   mask=torch.zeros(B, K, dtype=torch.bool), side=torch.zeros(B, K, 2),
                   face=torch.zeros(B, K, items[0]["face"].shape[1]), ftype=torch.full((B, K), -100))
        for b, x in enumerate(items):
            n = x["n"]
            out["mask"][b, :n] = True
            for k in ("side", "face", "ftype"):
                out[k][b, :n] = torch.from_numpy(x[k])
        for k in ("glob", "delta"):
            out[k] = torch.from_numpy(np.stack([x[k] for x in items]))
        for k, t in (("row", torch.long), ("target", torch.long), ("fake", torch.float32), ("has_delta", torch.float32)):
            out[k] = torch.tensor([x[k] for x in items], dtype=t)
        return out


# ------------------------------------------------------------------------------------- synthetic caption swaps
class CaptionSwaps:
    """Creates additional swapped captions from authentic captions of the training split.

    A swapped caption in DGM4 is an authentic caption of a different photograph that mentions the same name. The
    shared name and function words such as "in" or "with" are not labelled as manipulated; the remaining words are.
    This class reproduces the construction: it replaces a caption by one that shares a name and labels its words.
    The set of unlabelled function words is estimated from the swapped captions of the training split."""

    def __init__(self, cfg, frame, rows, embeddings):
        text, caption = frame["text"].values, frame["caption"].values
        self.text, self.caption, self.group, self.emb = text, caption, frame["group"].values, embeddings
        upper, lower, marked, total = Counter(), Counter(), Counter(), Counter()
        swapped, fake = np.array(frame["y"].tolist())[:, 2] == 1, frame["text_fake"].values
        for r in rows:
            raw = text[r].split()
            for w in raw:
                (upper if w[:1].isupper() else lower)[w.lower()] += 1
            words = caption[r].split(" ")
            if swapped[r] and len(words) == min(len(raw), cfg.MAX_WORDS):
                bad = set(frame["words"].values[r])
                for k, w in enumerate(words):
                    if not raw[k][:1].isupper():
                        total[w] += 1
                        marked[w] += k in bad
        self.neutral = {w for w, n in total.items() if n >= cfg.SWAP_MIN_COUNT and marked[w] < 0.5 * n}
        self.proper = {w for w, n in upper.items() if n > lower[w] and len(w) > 1 and w.isalpha()}
        self.names, self.index, known = {}, defaultdict(list), set()
        for r in rows:
            if not fake[r]:
                names = self.find_names(text[r])
                if names:
                    self.names[r] = names
                    if (self.group[r], caption[r]) not in known:
                        known.add((self.group[r], caption[r]))
                        for n in names:
                            self.index[n].append(r)

    def capitalised(self, text):
        return [w.lower() if w[:1].isupper() and w.lower() in self.proper else "" for w in text.split()]

    def find_names(self, text):
        """Pairs of consecutive proper nouns, e.g. ("angela", "merkel")."""
        w = self.capitalised(text)
        return sorted({(a, b) for a, b in zip(w, w[1:]) if a and b})

    def labels(self, r, q):
        """Word labels of caption ``q`` when it replaces caption ``r``."""
        shared = set(self.capitalised(self.text[r])) & set(self.capitalised(self.text[q])) - {""}
        return np.array([w not in shared and w not in self.neutral for w in self.caption[q].split(" ")], np.int64)

    def sample(self, r, candidates=4):
        """Row of a replacement caption, or None. The least similar of a few candidates is used, as in DGM4."""
        names = self.names.get(r)
        if not names:
            return None
        pool = self.index[names[np.random.randint(len(names))]]
        picks = [pool[k] for k in np.random.randint(len(pool), size=candidates)]
        picks = [q for q in picks if self.group[q] != self.group[r] and self.caption[q] != self.caption[r]]
        if not picks:
            return None
        e = np.asarray(self.emb[picks + [r]], np.float32)
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-6
        return picks[int((e[:-1] @ e[-1]).argmin())]


class CaptionDataset(Dataset):
    """Word pieces of a caption with frozen CLIP evidence of the photograph (input of the caption expert)."""

    def __init__(self, cfg, store, split, tokens, rows=None, swap=0.0):
        d = store["frames"][split]
        self.cfg, self.tok, self.prop, self.swap = cfg, tokens[split], Proposals(cfg, "detected"), swap
        load = lambda name: np.load(cfg.work("clip", name), mmap_mode="r")
        self.scene, self.region, self.txt = load("scene.npy"), load("region.npy"), load(f"text_{split}.npy")
        self.rows = np.arange(len(d)) if rows is None else np.asarray(rows)
        self.swaps = CaptionSwaps(cfg, d, self.rows, self.txt) if swap else None
        self.img, self.group, self.y = d["img"].values, d["group"].values, np.array(d["y"].tolist(), np.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, j):
        r = int(self.rows[j])
        i, y, q = int(self.img[r]), self.y[r, 2:], None
        if self.swaps is not None and not y.any() and np.random.rand() < self.swap:
            q = self.swaps.sample(r)
        lab = self.tok["lab"][r]
        if q is not None:                            # synthetic swap: words, labels and caption embedding of row q
            y = np.array([1, 0], np.float32)
            lab = np.concatenate([[-100], self.swaps.labels(r, q)[self.tok["wid"][q][1:]]])
        q = r if q is None else q
        return dict(row=r, ids=self.tok["ids"][q], lab=lab, y=y, group=int(self.group[r]),
                    scene=np.asarray(self.scene[i], np.float32), region=np.asarray(self.region[i], np.float32),
                    txt=np.asarray(self.txt[q], np.float32),
                    face=np.asarray(self.prop.feat[self.prop.rows(i)], np.float32))

    def collate(self, items):
        B, K, L = len(items), self.cfg.K, max(len(x["ids"]) for x in items)
        out = dict(ids=torch.zeros(B, L, dtype=torch.long), att=torch.zeros(B, L, dtype=torch.long),
                   lab=torch.full((B, L), -100), face=torch.zeros(B, K, items[0]["face"].shape[1]),
                   mask=torch.zeros(B, K, dtype=torch.bool))
        authentic, pair, w = {}, np.zeros((B, 2), np.int64), np.zeros(B, np.float32)
        for b, x in enumerate(items):
            n, m = len(x["ids"]), len(x["face"])
            out["ids"][b, :n], out["lab"][b, :n] = torch.from_numpy(x["ids"]), torch.from_numpy(x["lab"])
            out["att"][b, :n] = 1
            out["face"][b, :m], out["mask"][b, :m] = torch.from_numpy(x["face"]), True
            if not x["y"].any():
                authentic.setdefault(x["group"], b)
        for a, x in enumerate(items):                # manipulated caption <-> authentic caption of the same photograph
            if x["y"].any() and x["group"] in authentic:
                pair[a], w[a] = (a, authentic[x["group"]]), 1.0
        for k in ("scene", "region", "txt", "y"):
            out[k] = torch.from_numpy(np.stack([x[k] for x in items]))
        out["row"] = torch.tensor([x["row"] for x in items])
        out["pair"], out["pair_w"] = torch.from_numpy(pair), torch.from_numpy(w)
        return out
