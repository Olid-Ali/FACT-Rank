"""Stage 2: distributed training, inference and the experiment plan."""
import copy
import math
import os
import re
import time

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from . import common as C
from .data import CaptionDataset, FaceSetDataset, Proposals, SourceBatchSampler, apply_delta, prepare
from .features import caption_tokens
from .metrics import binary_metrics, grounding_iou, iou_summary, token_metrics
from .models import FACE_VARIANTS, TEXT_VARIANTS, CaptionExpert, FACTRank, caption_loss, face_loss, load_clip

GENERATORS = ("infoswap", "simswap", "HFGI", "StyleCLIP")


# ---------------------------------------------------------------------------------------- experiment plan
def run_name(kind, variant, seed, held_out=""):
    """Name of a controlled run."""
    return f"ctrl_{kind}_{variant}{'_wo_' + held_out if held_out else ''}_s{seed}"


def development_scores(cfg):
    """Best validation criterion of the finished development runs of the caption expert."""
    out = {}
    for v in ("full", "no_swaps", "large_encoder"):
        for s in cfg.SEEDS[:cfg.ABLATION_SEEDS]:
            rec = C.read_json(cfg.out("runs", run_name("text", v, s), "done.json"))
            if rec is not None:
                out[v, s] = rec["best"]
    return out


def select_design(cfg):
    """Two design decisions of the caption expert, taken on the validation split with runs on the training subset:
    synthetic caption swaps (mean of the seeds) and the size of the text encoder (first seed). Returns None until
    the required runs are finished."""
    best, seeds, first = development_scores(cfg), cfg.SEEDS[:cfg.ABLATION_SEEDS], cfg.SEEDS[0]
    if not all((v, s) in best for v in ("full", "no_swaps") for s in seeds) or ("large_encoder", first) not in best:
        return None
    mean = {v: np.mean([best[v, s] for s in seeds]) for v in ("full", "no_swaps")}
    large = bool(best["large_encoder", first] > best["full", first])
    return dict(swaps=bool(mean["full"] >= mean["no_swaps"]), large=large,
                reference=best["large_encoder" if large else "full", first])


def experiment_plan(cfg, design=None):
    """Ordered list of training runs.

    1. Development runs of the caption expert on the training subset. The validation split decides on the design.
    2. Final models of both experts with all seeds on the complete training split.
    3. Remaining ablation runs and unseen generators.
    The controlled runs (1 and 3) share one training subset, schedule and set of seeds."""
    def ctrl(kind, v, s, g=""):
        return dict(name=run_name(kind, v, s, g), kind=kind, variant=v, seed=s, fraction=cfg.CTRL_FRACTION, held_out=g,
                    epochs=cfg.CTRL_EPOCHS, large=v == "large_encoder", swaps=kind == "text" and v != "no_swaps", reference=None)

    def final(kind, s):
        text = kind == "text"
        large = text and design["large"]
        return dict(name=f"{kind}_s{s}", kind=kind, variant="full", seed=s, fraction=1.0, held_out="", large=large,
                    epochs=cfg.EPOCHS if not text else cfg.LARGE_EPOCHS if large else cfg.TEXT_EPOCHS,
                    swaps=text and design["swaps"], reference=design["reference"] if text else None)

    seeds = cfg.SEEDS[:cfg.ABLATION_SEEDS]
    plan = [ctrl("text", v, s) for s in seeds for v in ("full", "no_swaps")] + [ctrl("text", "large_encoder", cfg.SEEDS[0])]
    if design is None:
        return plan
    plan += [final(kind, s) for s in cfg.SEEDS for kind in ("text", "face")]
    unseen = lambda s: [ctrl("face", "full", s, g) for g in GENERATORS]
    for k, s in enumerate(seeds):
        plan += [ctrl("face", v, s) for v in FACE_VARIANTS]
        plan += [ctrl("text", v, s) for v in TEXT_VARIANTS if v not in ("full", "no_swaps", "large_encoder")]
        plan += unseen(s) if k == 0 else []
    for s in cfg.SEEDS[1:cfg.GENERALISATION_SEEDS]:
        plan += unseen(s)
    return plan + [ctrl("text", "large_encoder", s) for s in seeds[1:]]


def training_rows(df, job):
    """Rows used by a run. Subsets are drawn over news items, so that all versions of an item stay together."""
    rows = np.arange(len(df))
    if job["fraction"] < 1:
        items = np.unique(df.group.values)
        chosen = np.random.default_rng(0).permutation(items)[:int(len(items) * job["fraction"])]
        rows = rows[np.isin(df.group.values, chosen)]
    if job["held_out"]:
        rows = rows[df.generator.values[rows] != job["held_out"]]
    return rows


# --------------------------------------------------------------------------------------------- small tools
class Ema:
    """Exponential moving average of the weights, used for all evaluations."""

    def __init__(self, model, decay):
        self.model, self.decay, self.step = copy.deepcopy(model).eval().requires_grad_(False), decay, 0

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        a = [p for p in self.model.state_dict().values() if p.is_floating_point()]
        b = [p.detach() for p in model.state_dict().values() if p.is_floating_point()]
        torch._foreach_lerp_(a, b, 1 - d)


def make_loader(cfg, ds, batch_size=1, batch_sampler=None):
    w = cfg.NUM_WORKERS
    split = dict(batch_sampler=batch_sampler) if batch_sampler is not None else dict(batch_size=batch_size)
    return DataLoader(ds, num_workers=w, collate_fn=ds.collate, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=C.seed_worker, persistent_workers=batch_sampler is not None and w > 0,
                      prefetch_factor=cfg.PREFETCH if w else None, **split)


def param_groups(model, lr, lr_body, body, wd, layer_decay=1.0, layers=0):
    """Parameter groups with separate learning rates for heads and pretrained body. With ``layer_decay`` < 1 the
    learning rate of a transformer body decreases from its last layer towards the embeddings."""
    groups = {}
    for n, p in model.named_parameters():
        rate = lr
        if n.startswith(body):
            layer = re.search(r"\.layer\.(\d+)\.", n)
            rate = lr_body * layer_decay ** (layers - 1 - int(layer.group(1)) if layer else layers)
        groups.setdefault((rate, wd if p.ndim > 1 else 0.0), []).append(p)
    return [dict(params=v, lr=rate, weight_decay=decay) for (rate, decay), v in groups.items()]


# ----------------------------------------------------------------------------------------------- inference
@torch.no_grad()
def predict_face(cfg, model, ds, flip=False):
    """Distributed inference; every record is evaluated exactly once. With ``flip=True`` the scores of the
    photograph and of its mirror image are averaged."""
    keep = ("row", "s", "null", "margin", "type", "delta")
    views = []
    for mirrored in ((False, True) if flip else (False,)):
        view = copy.copy(ds)
        view.rows, view.flip = ds.rows[C.rank()::C.world()], mirrored
        parts = {k: [] for k in keep}
        for b in C.DevicePrefetcher(make_loader(cfg, view, cfg.BS * 2)):
            with C.autocast():
                o = model(b)
            o["row"] = b["row"]
            for k in keep:
                parts[k].append(o[k])
        out = C.gather_arrays({k: torch.cat(v).cpu().numpy() for k, v in parts.items()})
        order = np.argsort(out["row"])
        views.append({k: v[order] for k, v in out.items()})
        if mirrored:
            views[-1]["delta"][..., 0] *= -1             # horizontal offsets change sign in the mirror image
    return {k: views[0][k] if k == "row" else np.mean([v[k] for v in views], 0) for k in keep}


@torch.no_grad()
def predict_text(cfg, model, ds):
    """Distributed inference. Word-piece probabilities of all captions are stored in one packed array."""
    ds = copy.copy(ds)
    ds.rows = ds.rows[C.rank()::C.world()]
    row, sent, length, prob, lab = [], [], [], [], []
    for b in C.DevicePrefetcher(make_loader(cfg, ds, cfg.TEXT_BS * 4)):
        with C.autocast():
            o = model(b)
        ok = b["lab"] >= 0
        row.append(b["row"].cpu().numpy()); sent.append(o["sent"].cpu().numpy())
        length.append(ok.sum(1).cpu().numpy())
        prob.append(o["token"].sigmoid()[ok].cpu().numpy()); lab.append(b["lab"][ok].cpu().numpy())
    a = C.gather_arrays(dict(row=np.concatenate(row), sent=np.concatenate(sent), length=np.concatenate(length)))
    t = C.gather_arrays(dict(prob=np.concatenate(prob), lab=np.concatenate(lab).astype(np.int8)))
    start, order = np.concatenate([[0], np.cumsum(a["length"])]), np.argsort(a["row"])
    pick = np.concatenate([np.arange(start[k], start[k + 1]) for k in order]).astype(int)
    return dict(row=a["row"][order], sent=a["sent"][order], length=a["length"][order], prob=t["prob"][pick], lab=t["lab"][pick])


# -------------------------------------------------------------------------------------- decisions from scores
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def table_for(cfg, store, split, source="detected"):
    """Annotations and padded proposals aligned with the records of a split."""
    df, prop = store["frames"][split], Proposals(cfg, source)
    boxes, mask = np.zeros((len(df), cfg.K, 4), np.float32), np.zeros((len(df), cfg.K), bool)
    for r, i in enumerate(df.img.values):
        b = prop.boxes[prop.rows(int(i))]
        boxes[r, :len(b)], mask[r, :len(b)] = b, True
    gt = np.array([g if g is not None else [0, 0, 0, 0] for g in df["gt"]], np.float32)
    return dict(boxes=boxes, mask=mask, wh=prop.wh[df.img.values], gt=gt, fake=df.face_fake.values, img=df.img.values,
                generator=df.generator.values, y=np.array(df.y.tolist()))


def decide(pred, tab, tau, refine=True):
    """Selected face, refined box and photograph-level decision."""
    choice = np.where(tab["mask"], pred["s"], -1e9).argmax(1)
    r = np.arange(len(choice))
    box = tab["boxes"][r, choice]
    if refine:
        box = apply_delta(box, pred["delta"][r, choice], tab["wh"])
    p = sigmoid(pred["margin"])
    return dict(choice=choice, box=box, p=p, fake=p > tau, iou=grounding_iou(box, p > tau, tab["gt"], tab["fake"]))


def tune_face(pred, tab, refine=True):
    """Decision threshold that maximises the mean of the three IoU metrics on the validation split."""
    d = decide(pred, tab, 0.5, refine)
    every = np.ones(len(d["p"]), bool)
    hit, best = grounding_iou(d["box"], every, tab["gt"], every), (-1.0, 0.5)
    for tau in np.linspace(0.1, 0.9, 81):
        f = d["p"] > tau
        iou = np.where(tab["fake"], np.where(f, hit, 0), ~f)
        best = max(best, (np.mean(list(iou_summary(iou).values())), float(tau)))
    return best[1]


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


def word_scores(pred, gamma, threshold):
    return token_metrics(*word_counts(pred, gamma, threshold).sum(0))


# ------------------------------------------------------------------------------------------------ training
class Session:
    """Data and tables shared by all runs of a process."""

    def __init__(self, cfg):
        self.cfg, self.store, self.tables = cfg, prepare(cfg), {}
        self.words = caption_tokens(cfg, self.store)
        base, scene = (load_clip(cfg, n)[0].config for n in (cfg.CLIP_NAME, cfg.SCENE_NAME))
        self.face_dim, self.scene_dim, self.region_dim = base.projection_dim, scene.projection_dim, scene.vision_config.hidden_size

    def table(self, split, source="detected"):
        if (split, source) not in self.tables:
            self.tables[split, source] = table_for(self.cfg, self.store, split, source)
        return self.tables[split, source]


def build(sess, job, scale=1.0):
    """Dataset factory, model, parameter groups, micro-batch size per GPU and accumulation steps of a run."""
    cfg = sess.cfg
    if job["kind"] == "face":
        flags = FACE_VARIANTS[job["variant"]]
        pixels = flags.get("forensic", True)
        data = lambda sp, **k: FaceSetDataset(cfg, sess.store, sp, pixels=pixels, **k)
        model = FACTRank(cfg, sess.face_dim, pretrained=not cfg.SMOKE_TEST, **flags).to(C.device())
        if pixels:
            model.forensic.cnn.to(memory_format=torch.channels_last)
        return data, model, param_groups(model, cfg.LR, cfg.LR_CNN, "forensic.cnn", cfg.WD), cfg.BS, 1
    swap = cfg.P_SWAP if job["swaps"] else 0.0
    data = lambda sp, train=False, **k: CaptionDataset(cfg, sess.store, sp, sess.words, swap=swap if train else 0.0, **k)
    model = CaptionExpert(cfg, sess.scene_dim, sess.region_dim, sess.face_dim, large=job["large"],
                          **TEXT_VARIANTS[job["variant"]]).to(C.device())
    lr = (cfg.LARGE_LR if job["large"] else cfg.TEXT_LR) * scale
    groups = param_groups(model, cfg.TEXT_LR_HEAD * scale, lr, "encoder", cfg.TEXT_WD, cfg.TEXT_LAYER_DECAY,
                          model.encoder.config.num_hidden_layers)
    return data, model, groups, *((cfg.LARGE_BS, cfg.LARGE_ACCUM) if job["large"] else (cfg.TEXT_BS, 1))


def validate(sess, job, model, dataset):
    """Validation metrics and the checkpoint selection criterion."""
    if job["kind"] == "face":
        pred, tab = predict_face(sess.cfg, model, dataset), sess.table("val")
        d = decide(pred, tab, tune_face(pred, tab))
        m = dict(**iou_summary(d["iou"]), AUC=binary_metrics(tab["fake"], d["p"])["AUC"])
        return m, (m["IoU50"] + m["AUC"]) / 2
    pred = predict_text(sess.cfg, model, dataset)
    m = dict(F1=word_scores(pred, *tune_words(pred))["F1"],
             AUC=binary_metrics(sess.store["frames"]["val"].text_fake.values, pred["sent"].max(1))["AUC"])
    return m, (m["F1"] + m["AUC"]) / 2


def run_job(sess, job):
    """Train and evaluate one model. Returns "done", "paused" if the time budget is exhausted (a paused run continues
    from its last checkpoint in the next session), or "restart".

    Stability check: after one epoch on the complete training split, a caption model must reach the validation
    criterion that the development run reached with a fraction of the data. Otherwise the optimisation has failed;
    the run is started once more with half the learning rate, and the restart is recorded."""
    cfg, dev = sess.cfg, C.device()
    face = job["kind"] == "face"
    paired = not face and job["variant"] != "no_pairing"
    folder = os.path.dirname(cfg.out("runs", job["name"], "x"))
    done, last, best_path, restart = (os.path.join(folder, f) for f in ("done.json", "last.pt", "best.pt", "restart.json"))
    failed = C.broadcast(C.read_json(restart))
    C.seed_everything(job["seed"])
    df = sess.store["frames"]["train"]
    rows = training_rows(df, job)
    data, model, groups, bs, accum = build(sess, job, scale=0.5 if failed else 1.0)
    train, val = data("train", rows=rows, train=True), data("val")
    sampler = SourceBatchSampler(df.group.values[rows], bs, C.rank(), C.world(), job["seed"], paired)
    loader = make_loader(cfg, train, batch_sampler=sampler)
    steps = max(len(loader) // accum, 1)
    total = steps * job["epochs"]
    warm = max(int((cfg.WARMUP if face else cfg.TEXT_WARMUP) * total), 1)
    opt = torch.optim.AdamW(groups, fused=dev.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm else
                                              0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (t - warm) / max(total - warm, 1))))
    scaler, ema = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda"), Ema(model, cfg.EMA)
    state = dict(epoch=0, best=-1.0, history=[], seconds=0.0)

    if os.path.exists(last):                                  # recovery after an interrupted session
        ck = torch.load(last, map_location=dev, weights_only=False)
        for obj, key in ((model, "model"), (ema.model, "ema"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            obj.load_state_dict(ck[key])
        ema.step, state = ck["ema_step"], ck["state"]
        C.log(f"  resumed after epoch {state['epoch']}")
    net = DDP(model, device_ids=[dev.index] if dev.type == "cuda" else None, gradient_as_bucket_view=True) \
        if C.world() > 1 else model
    C.log(f"[{job['name']}] {len(rows):,} training pairs | {C.world()} x {bs} per step | {total:,} steps")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(state["epoch"], job["epochs"]):
        t0, seen, sums, k = time.time(), 0, {}, 0
        sampler.set_epoch(epoch)
        net.train()
        batches = C.DevicePrefetcher(loader)
        for k, b in enumerate(batches, 1):
            update = k % accum == 0
            with net.no_sync() if (not update and C.world() > 1) else torch.enable_grad():
                with C.autocast():
                    o = net(b)
                loss, terms = (face_loss if face else caption_loss)(o, b, cfg, paired)
                # every output stays in the graph, as DDP requires a gradient for each parameter
                loss = loss + 0.0 * sum(v.clamp(-1, 1).sum() for v in o.values())
                scaler.scale(loss / accum).backward()
            if update:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.CLIP_GRAD)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                ema.update(model); sched.step()
            seen += len(b["row"])
            for n, v in terms.items():
                sums[n] = sums.get(n, 0) + v
        losses = {f"loss_{n}": float(v) / max(k, 1) for n, v in sums.items()}
        train_s = time.time() - t0
        m, score = validate(sess, job, ema.model, val)
        epoch_s = time.time() - t0
        rec = dict(epoch=epoch + 1, **losses, **m, selection=score, train_seconds=train_s, epoch_seconds=epoch_s,
                   pairs_per_second=seen * C.world() / train_s, data_wait_pct=100 * batches.wait / train_s,
                   peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0)
        state["epoch"], state["seconds"] = epoch + 1, state["seconds"] + epoch_s
        state["history"].append(rec)
        score = float(np.nan_to_num(score, nan=0.0))
        if epoch == 0 and job["reference"] and not failed and C.broadcast(score < job["reference"] - cfg.STABILITY_MARGIN):
            C.log(f"  epoch 1 | validation criterion {score:.2f} is below the development run ({job['reference']:.2f}): "
                  "restart with half the learning rate")
            if C.is_main():
                C.write_json(dict(reason="stability check", history=state["history"]), restart)
            C.barrier()
            return "restart"
        improved = C.broadcast(score > state["best"])
        state["best"] = max(score, state["best"])
        if C.is_main():
            if improved:
                C.save_atomic({n: v.half() if v.is_floating_point() else v for n, v in ema.model.state_dict().items()}, best_path)
            if epoch + 1 < job["epochs"]:
                C.save_atomic(dict(model=model.state_dict(), ema=ema.model.state_dict(), ema_step=ema.step, opt=opt.state_dict(),
                                   sched=sched.state_dict(), scaler=scaler.state_dict(), state=state), last)
        C.log(f"  epoch {epoch + 1}/{job['epochs']} | " + " ".join(f"{n} {v:.2f}" for n, v in m.items()) +
              f" | {rec['pairs_per_second']:.0f} pairs/s, data wait {rec['data_wait_pct']:.0f}%, {epoch_s:.0f} s" + (" *" if improved else ""))
        if epoch + 1 < job["epochs"] and C.broadcast(C.seconds_left() < 1.15 * epoch_s + 240):
            C.log("  time budget reached; the checkpoint is saved for the next session")
            return "paused"

    # Final predictions of the selected checkpoint
    C.barrier()
    ema.model.load_state_dict({n: v.float() if v.is_floating_point() else v for n, v in
                               torch.load(best_path, map_location=dev, weights_only=True).items()})
    final = job["fraction"] == 1
    for sp, source in [("val", "detected"), ("test", "detected")] + ([("test", "released")] if face and final else []):
        p = predict_face(cfg, ema.model, data(sp, source=source), flip=True) if face else predict_text(cfg, ema.model, data(sp))
        if C.is_main():
            np.savez_compressed(os.path.join(folder, f"{sp}_{source}.npz"),
                                **{n: v.astype(np.float32) if v.dtype.kind == "f" else v for n, v in p.items()})
    if C.is_main():
        if os.path.exists(last):
            os.remove(last)
        if not final:
            os.remove(best_path)
        C.write_json(dict(job=job, restarted=failed is not None, **state, training_pairs=len(rows), parameters=sum(p.numel() for p in model.parameters())), done)
    C.barrier()
    return "done"


def execute(sess, plan, status, rate):
    """Process a list of runs within the time budget. Returns False if a run was interrupted by the budget."""
    cfg = sess.cfg
    for job in plan:
        path, size = cfg.out("runs", job["name"], "done.json"), (job["kind"], job["large"])
        work = len(training_rows(sess.store["frames"]["train"], job)) * job["epochs"]
        rec = C.read_json(path)
        if rec is None:
            known = rate.get((*size, job["fraction"]), max([v for k, v in rate.items() if k[:2] == size], default=0.0))
            guess = 1.15 * work * known                       # seconds, estimated from earlier runs of the same type
            started = os.path.exists(cfg.out("runs", job["name"], "last.pt"))
            if C.broadcast(C.seconds_left() < max(guess, 0 if cfg.SMOKE_TEST else 300) and not started):
                status[job["name"]] = "not started"
                C.log(f"[{job['name']}] estimated {guess / 60:.0f} min, remaining {C.seconds_left() / 60:.0f} min: postponed")
                continue
            state = "restart"
            while state == "restart":
                state = run_job(sess, job)
            status[job["name"]] = state
            if state == "paused":
                return False
            C.barrier()
            rec = C.read_json(path)
        status[job["name"]] = "done"
        if job["variant"] != "no_forensic":                   # this variant is not representative of the run time
            rate[(*size, job["fraction"])] = rec["seconds"] / max(work, 1)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return True


def run(cfg):
    sess, status, rate = Session(cfg), {}, {}
    completed = execute(sess, experiment_plan(cfg), status, rate)
    design = C.broadcast(select_design(cfg))
    if design is not None:
        C.log(f"Design selected on the validation split: synthetic swaps = {design['swaps']}, large text encoder = {design['large']}")
        plan = experiment_plan(cfg, design)
        if completed:
            execute(sess, plan, status, rate)
        status = {j["name"]: status.get(j["name"], "not started") for j in plan}
    if C.is_main():
        C.write_json(dict(design=design, runs=status), cfg.out("status.json"))
