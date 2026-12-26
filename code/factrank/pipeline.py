"""End-to-end system: a photograph and its caption in, a complete analysis out.

    from factrank.pipeline import Pipeline
    system = Pipeline.from_output("factrank_out")
    result = system.analyse([photo], ["Caption of the photograph"])[0]

The module repeats every step of the experiments (face detection, CLIP features, both experts, late fusion) for new
images. As a distributed stage it measures the robustness of the system against image corruptions.
"""
import os
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import common as C
from .config import Config
from .data import CORRUPTIONS, LABELS, ImageReader, Proposals, apply_delta, clean_caption, corrupt, crop_square, prepare
from .engine import sigmoid
from .features import _Images, apply_mtcnn, detector_input, load_mtcnn, to_proposals, word_piece_tokenizer
from .metrics import grounding_iou
from .models import CaptionExpert, ClipFeatures, FACTRank, load_clip


class Pipeline:
    """Complete system. Several runs per expert are averaged (ensemble)."""

    def __init__(self, cfg, face_runs, text_runs, decision):
        self.cfg, self.dev, self.rule = cfg, C.device(), decision
        self.detector = None if cfg.SMOKE_TEST else load_mtcnn(cfg, self.dev)
        base, _ = load_clip(cfg, cfg.CLIP_NAME)
        scene, self.clip_tokenizer = load_clip(cfg, cfg.SCENE_NAME)
        self.base, self.scene = ClipFeatures(base).to(self.dev), ClipFeatures(scene).to(self.dev)
        self.tokenizer = word_piece_tokenizer(cfg)
        self.face = [self.restore(n, lambda job: FACTRank(cfg, base.config.projection_dim, pretrained=False)) for n in face_runs]
        self.text = [self.restore(n, lambda job: CaptionExpert(
            cfg, scene.config.projection_dim, scene.config.vision_config.hidden_size, base.config.projection_dim,
            large=job["large"])) for n in text_runs]

    @classmethod
    def from_output(cls, folder, seeds=None):
        """Load the final models and the fitted decision rule from an output folder of the experiments."""
        import joblib
        cfg = Config.load(os.path.join(folder, "config.json"))
        cfg.OUT = folder
        seeds = seeds or cfg.SEEDS
        return cls(cfg, [f"face_s{s}" for s in seeds], [f"text_s{s}" for s in seeds], joblib.load(cfg.out("decision.joblib")))

    def restore(self, name, build):
        model = build(C.read_json(self.cfg.out("runs", name, "done.json"))["job"])
        state = torch.load(self.cfg.out("runs", name, "best.pt"), map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
        return model.to(self.dev).eval()

    # ------------------------------------------------------------------------------------------------ steps
    def detect(self, images):
        """Face proposals of each image: (boxes, confidences, number of detections)."""
        x, meta = _Images.collate(detector_input(images, self.cfg.DET_MAX_SIDE))
        found = apply_mtcnn(self.detector, x.to(self.dev))
        return [to_proposals(self.cfg, b, p, w, h, f) for (b, p), (w, h, f, _) in zip(found, meta)]

    def encode(self, net, views):
        x = torch.from_numpy(np.stack(views).transpose(0, 3, 1, 2).copy()).to(self.dev)
        e, tokens = net.image(x)
        return e, tokens

    def face_batch(self, images, boxes):
        """Input tensors of the face expert."""
        c, n = self.cfg, [len(b) for b in boxes]
        views = [cv2.resize(i, (224, 224), interpolation=cv2.INTER_AREA) for i in images]
        views += [crop_square(i, b, c.CLIP_CONTEXT, 224) for i, bs in zip(images, boxes) for b in bs]
        e, _ = self.encode(self.base, views)
        crops = np.stack([crop_square(i, b, c.CONTEXT, c.CROP) for i, bs in zip(images, boxes) for b in bs])
        mask = torch.arange(c.K, device=self.dev)[None] < torch.tensor(n, device=self.dev)[:, None]
        side = np.zeros((len(images), c.K, 2), np.float32)
        for k, b in enumerate(boxes):
            side[k, :len(b)] = np.log(np.maximum(b[:, 2:] - b[:, :2], 1.0)) / 5.0
        face = e.new_zeros(len(images), c.K, e.shape[1])
        face[mask] = e[len(images):]
        return dict(crops=torch.from_numpy(crops.transpose(0, 3, 1, 2).copy()).to(self.dev), mask=mask, face=face,
                    glob=e[:len(images)], side=torch.from_numpy(side).to(self.dev))

    def run_face(self, batch):
        """Predictions of the face expert, averaged over runs and over the mirrored crops."""
        out = []
        for flip in (False, True):
            b = dict(batch, crops=batch["crops"].flip(-1)) if flip else batch
            for net in self.face:
                o = {k: v.float().cpu().numpy() for k, v in net(b).items()}
                if flip:
                    o["delta"][..., 0] *= -1
                out.append(o)
        return {k: np.mean([o[k] for o in out], 0) for k in out[0]}

    def run_text(self, images, captions, batch):
        """Predictions of the caption expert, averaged over runs, and the word index of every word piece."""
        c, B = self.cfg, len(images)
        scene, tokens = self.encode(self.scene, [cv2.resize(i, (224, 224), interpolation=cv2.INTER_AREA) for i in images])
        region = torch.nn.functional.adaptive_avg_pool2d(tokens, c.PATCH_GRID).flatten(2).transpose(1, 2)

        def pad(seq):
            ids = torch.zeros(B, max(map(len, seq)), dtype=torch.long, device=self.dev)
            for k, s in enumerate(seq):
                ids[k, :len(s)] = torch.tensor(s, device=self.dev)
            length = torch.tensor([len(s) for s in seq], device=self.dev)
            return ids, (torch.arange(ids.shape[1], device=self.dev)[None] < length[:, None]).long()

        enc = self.tokenizer([clean_caption(t, c.MAX_WORDS) for t in captions], max_length=128, truncation=True)
        ids, att = pad([s[:-1] for s in enc["input_ids"]])
        txt = self.scene.text(*pad(self.clip_tokenizer(list(captions))))
        b = dict(ids=ids, att=att, scene=scene, region=region, txt=txt, face=batch["face"], mask=batch["mask"])
        out = [net(b) for net in self.text]
        sent = np.mean([o["sent"].float().cpu().numpy() for o in out], 0)
        prob = np.mean([o["token"].float().sigmoid().cpu().numpy() for o in out], 0)
        return dict(sent=sent), prob, [enc.word_ids(k)[1:-1] for k in range(B)]

    @torch.no_grad()
    def analyse(self, images, captions, proposals=None):
        """Analyse RGB images (uint8 arrays) with their captions. ``proposals`` replaces the face detector."""
        found = proposals or self.detect(images)
        boxes = [np.asarray(f[0], np.float32) for f in found]
        with C.autocast():
            batch = self.face_batch(images, boxes)
            face = self.run_face(batch)
            text, prob, word_ids = self.run_text(images, captions, batch)
        mask = batch["mask"].cpu().numpy()
        p_pair, p_type = self.rule.fuse(face, text, mask)
        results = []
        for k, img in enumerate(images):
            n, (h, w) = len(boxes[k]), img.shape[:2]
            choice = int(face["s"][k, :n].argmax())
            slots = np.append(face["s"][k, :n], face["null"][k])
            slots = np.exp(slots - slots.max())
            box = apply_delta(boxes[k][choice], face["delta"][k, choice], np.array([w, h], np.float32))
            pieces = prob[k, 1:1 + len(word_ids[k])] * sigmoid(text["sent"][k]).max() ** self.rule.gamma
            words, ids = clean_caption(captions[k], self.cfg.MAX_WORDS).split(" "), np.array(word_ids[k], int)
            word_prob = np.array([pieces[ids == j].max() if (ids == j).any() else 0.0 for j in range(len(words))])
            p_face = float(sigmoid(face["margin"][k]))
            results.append(dict(
                probability=float(p_pair[k]), manipulated=bool(p_pair[k] > 0.5),
                types={t: float(p_type[k, j]) for j, t in enumerate(LABELS)},
                type_flags={t: bool(p_type[k, j] >= self.rule.type_thresholds[j]) for j, t in enumerate(LABELS)},
                faces=boxes[k], face_scores=(slots / slots.sum())[:n], null_score=float((slots / slots.sum())[n]),
                face_probability=p_face, face_flag=p_face > self.rule.tau, choice=choice, box=box,
                words=words, word_scores=word_prob, word_flags=word_prob >= self.rule.word_threshold,
                pieces=pieces >= self.rule.word_threshold))
        return results


# ------------------------------------------------------------------------------------------ robustness stage
class _Photos(Dataset):
    """Test photographs with an optional corruption."""

    def __init__(self, store, rows, kind):
        d = store["frames"]["test"].iloc[rows]
        self.read, self.img, self.text, self.rows, self.kind = ImageReader(store["archives"], store["index"]), d.img.values, d.text.values, rows, kind

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, j):
        return int(self.rows[j]), int(self.img[j]), corrupt(self.read(self.img[j])[0], self.kind, seed=int(self.rows[j])), self.text[j]


def run(cfg):
    """Apply the end-to-end system to a random sample of test pairs, without and with image corruptions."""
    import joblib
    from .features import caption_tokens
    final = cfg.out("robustness.npz")
    if os.path.exists(final):
        return C.log("Robustness results found - skipped")
    store = prepare(cfg)
    runs = [s for s in cfg.SEEDS if all(os.path.exists(cfg.out("runs", f"{k}_s{s}", "done.json")) for k in ("face", "text"))]
    system = Pipeline(cfg, [f"face_s{s}" for s in runs], [f"text_s{s}" for s in runs], joblib.load(cfg.out("decision.joblib")))
    test, labels = store["frames"]["test"], caption_tokens(cfg, store)["test"]["lab"]
    rows = np.sort(np.random.default_rng(0).permutation(len(test))[:cfg.ROBUST_PHOTOS])
    cached = Proposals(cfg, "detected") if cfg.SMOKE_TEST else None
    results = {}
    for kind in ("", *CORRUPTIONS):
        if C.broadcast(C.seconds_left() < -1200):                 # keep a reserve before the session limit
            C.log("  session limit is close; remaining corruptions are skipped")
            break
        t0, parts = time.time(), []
        loader = DataLoader(_Photos(store, rows[C.rank()::C.world()], kind), 16, num_workers=cfg.NUM_WORKERS, collate_fn=list)
        for items in loader:
            given = [(cached.boxes[cached.rows(i)], None, 0) for _, i, _, _ in items] if cached else None
            out = system.analyse([x[2] for x in items], [x[3] for x in items], given)
            for (r, *_), o in zip(items, out):
                gt = test["gt"].values[r]
                y, z = labels[r][1:] == 1, o["pieces"]
                iou = grounding_iou(o["box"][None], np.array([o["face_flag"]]), np.array([gt if gt is not None else [0] * 4], np.float32),
                                    np.array([test.face_fake.values[r]]))[0]
                parts.append([r, o["probability"], o["face_probability"], o["face_flag"], iou, (y & z).sum(), (~y & z).sum(), (y & ~z).sum()])
        a = C.gather_arrays(dict(x=np.array(parts, np.float64).reshape(-1, 8)))["x"]
        results[kind or "none"] = a[np.argsort(a[:, 0])]
        C.log(f"  [{kind or 'no corruption'}] {len(a):,} pairs, {len(a) / (time.time() - t0):.1f} pairs/s")
    if C.is_main():
        np.savez(final, **results)
