"""Networks and training objectives of the face expert (FACT-Rank) and the caption expert."""
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------------------------- frozen CLIP encoder
class HashTokenizer:
    """Vocabulary-free tokenizer for the software test."""

    def __call__(self, texts):
        import zlib
        return [[1] + [2 + zlib.crc32(w.encode()) % 990 for w in t.lower().split()][:75] + [999] for t in texts]


def load_clip(cfg, name):
    from transformers import CLIPConfig, CLIPModel, CLIPTokenizerFast
    if cfg.SMOKE_TEST:
        c = CLIPConfig(text_config=dict(vocab_size=1000, hidden_size=64, intermediate_size=64, num_hidden_layers=1,
                                        num_attention_heads=2, eos_token_id=999, bos_token_id=1, pad_token_id=0),
                       vision_config=dict(hidden_size=64, intermediate_size=64, num_hidden_layers=1,
                                          num_attention_heads=2, image_size=224, patch_size=32), projection_dim=64)
        torch.manual_seed(0)
        return CLIPModel(c).eval().requires_grad_(False), HashTokenizer()
    tok = CLIPTokenizerFast.from_pretrained(name)
    model = CLIPModel.from_pretrained(name).float().eval().requires_grad_(False)
    return model, lambda texts: tok(texts, truncation=True, max_length=77)["input_ids"]


class ClipFeatures(nn.Module):
    """Image embedding, spatial patch tokens and text embedding of a frozen CLIP model."""

    def __init__(self, clip):
        super().__init__()
        self.clip = clip
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1), False)
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1), False)

    @torch.no_grad()
    def image(self, u8):
        o = self.clip.vision_model(pixel_values=(u8.float() / 255 - self.mean) / self.std)
        patches = o.last_hidden_state[:, 1:].float()
        side = int(patches.shape[1] ** 0.5)
        return self.clip.visual_projection(o.pooler_output).float(), patches.transpose(1, 2).unflatten(2, (side, side))

    @torch.no_grad()
    def text(self, ids, att):
        o = self.clip.text_model(input_ids=ids, attention_mask=att)
        return self.clip.text_projection(o.pooler_output).float()


# ---------------------------------------------------------------------------------------- forensic branch
class SRM(nn.Module):
    """Three fixed high-pass filters from steganalysis (Fridrich & Kodovsky, 2012)."""

    def __init__(self):
        super().__init__()
        a = np.array([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]]) / 4
        b = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2],
                      [-1, 2, -2, 2, -1]]) / 12
        c = np.zeros((5, 5))
        c[2, 1:4] = np.array([1, -2, 1]) / 2
        self.register_buffer("w", torch.tensor(np.stack([a, b, c])[:, None], dtype=torch.float32))

    def forward(self, gray255):
        return F.conv2d(gray255, self.w, padding=2).clamp(-3, 3)


def spectral_profile(gray, bins=16):
    """Log radial power spectrum. Computed in FP32: half-precision FFTs support only power-of-two sizes."""
    g = gray.float().squeeze(1)
    S = torch.fft.rfft2(g - g.mean((-2, -1), keepdim=True), norm="ortho").abs().square()
    H, W = g.shape[-2:]
    fy, fx = torch.fft.fftfreq(H, device=g.device), torch.fft.rfftfreq(W, device=g.device)
    r = ((fy[:, None].square() + fx.square()).sqrt() / 0.5 * bins).long().clamp(max=bins - 1).flatten()
    energy = torch.zeros(len(g), bins, device=g.device).index_add_(1, r, S.flatten(1))
    count = torch.zeros(bins, device=g.device).index_add_(0, r, torch.ones_like(r, dtype=torch.float32))
    return torch.log(energy / count + 1e-6) / 10


class ForensicBranch(nn.Module):
    """Describes one face crop by an RGB network, a noise-residual network and a spectral profile.
    The spatial feature map is returned as well, because box refinement depends on the position of the face border."""

    def __init__(self, cfg, pretrained):
        super().__init__()
        self.cnn = timm.create_model(cfg.CNN_NAME, pretrained=pretrained, num_classes=0, global_pool="",
                                     drop_path_rate=cfg.DROP_PATH)
        self.channels = self.cnn.num_features
        stats = getattr(self.cnn, "pretrained_cfg", None) or {}
        self.register_buffer("mean", torch.tensor(stats.get("mean", (0.5,) * 3)).view(1, 3, 1, 1), False)
        self.register_buffer("std", torch.tensor(stats.get("std", (0.5,) * 3)).view(1, 3, 1, 1), False)
        self.srm = SRM()
        block = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.BatchNorm2d(o), nn.GELU())
        self.noise = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        d = cfg.D
        self.proj = nn.Sequential(nn.Linear(self.channels + 128 + 16, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.2))

    def forward(self, u8):
        x = u8.float() / 255
        gray = 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:]
        fmap = self.cnn(((x - self.mean) / self.std).to(memory_format=torch.channels_last))
        with torch.autocast(x.device.type, enabled=False):
            spectrum, residual = spectral_profile(gray), self.srm(gray * 255)
        return self.proj(torch.cat([fmap.mean((2, 3)), self.noise(residual), spectrum], -1)), fmap


# -------------------------------------------------------------------------------------------- face expert
FACE_VARIANTS = {                   # ablation variant -> settings that differ from the full model
    "full": {},
    "no_forensic": dict(forensic=False),
    "no_semantic": dict(semantic=False),
    "no_joint": dict(joint=False),
}


class FACTRank(nn.Module):
    """Scores all faces of a photograph together with a NULL slot that represents "no face is manipulated".

    Each face is described by forensic evidence and CLIP semantics. A transformer layer over the photograph token
    and the faces lets every score depend on the complete set. The model returns

        s_k      score of face k          type_k    authentic / swapped / attribute edited
        s_NULL   score of the NULL slot   delta_k   offsets that refine the box of face k

    The manipulated face is argmax_k s_k, and P(manipulated) = sigmoid(logsumexp_k s_k - s_NULL).
    """

    def __init__(self, cfg, clip_dim, pretrained=True, forensic=True, semantic=True, joint=True):
        super().__init__()
        d = cfg.D
        self.use_forensic, self.use_semantic, self.joint = forensic, semantic, joint
        if forensic:
            self.forensic = ForensicBranch(cfg, pretrained)
            self.box_conv = nn.Sequential(nn.Conv2d(self.forensic.channels, 64, 1), nn.GELU(),
                                          nn.AdaptiveAvgPool2d(4), nn.Flatten())
        if semantic:
            self.semantic = nn.Sequential(nn.Linear(clip_dim, d), nn.LayerNorm(d), nn.GELU())
        self.fuse = nn.Sequential(nn.Linear(d * (forensic + semantic) + 2, d), nn.LayerNorm(d), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(d, d))
        self.photo = nn.Sequential(nn.Linear(clip_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        if joint:
            self.encoder = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.score = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.null = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.type_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))
        self.box = nn.Sequential(nn.Linear(d + 2 + (1024 if forensic else 0), d), nn.GELU(), nn.Linear(d, 4))
        nn.init.zeros_(self.box[-1].weight)      # refinement starts as the identity
        nn.init.zeros_(self.box[-1].bias)

    def forward(self, b):
        mask = b["mask"]
        B, K = mask.shape
        parts, spatial = [b["side"]], None

        def unpack(x):                           # packed (N, c) -> padded (B, K, c)
            return x.new_zeros(B, K, x.shape[-1]).masked_scatter(mask[..., None], x)

        if self.use_forensic:
            f, fmap = self.forensic(b["crops"])
            parts.append(unpack(f))
            spatial = unpack(self.box_conv(fmap))
        if self.use_semantic:
            parts.append(self.semantic(F.normalize(b["face"], dim=-1)))
        z = self.fuse(torch.cat(parts, -1))
        photo = self.photo(F.normalize(b["glob"], dim=-1))
        if self.joint:
            tokens = torch.cat([photo[:, None], z], 1)
            tokens = self.encoder(tokens, src_key_padding_mask=torch.cat([mask.new_zeros(B, 1), ~mask], 1))
            photo, z = tokens[:, 0], tokens[:, 1:]
        s = self.score(z).squeeze(-1).float().masked_fill(~mask, -1e4)
        null = self.null(photo).squeeze(-1).float()
        reg = [z, b["side"]] + ([spatial] if spatial is not None else [])
        return dict(s=s, null=null, margin=torch.logsumexp(s, -1) - null, type=self.type_head(z).float(),
                    delta=self.box(torch.cat(reg, -1)).float() * 0.2)


def listwise_loss(scores, target, mask, eps):
    """Cross-entropy over {faces, NULL} with label smoothing restricted to existing slots."""
    valid = torch.cat([mask, mask.new_ones(len(mask), 1)], 1).float()
    logp, keep = F.log_softmax(scores, -1), (target >= 0).float()
    nll = -logp.gather(1, target.clamp(min=0)[:, None]).squeeze(1)
    smooth = -(logp * valid).sum(1) / valid.sum(1)
    return (((1 - eps) * nll + eps * smooth) * keep).sum() / keep.sum().clamp(min=1)


def giou_loss(delta, target):
    """Generalised IoU loss (Rezatofighi et al., 2019) in the coordinate frame of the proposal."""
    def corners(d):
        c, h = d[:, :2], d[:, 2:].clamp(-1, 1).exp() / 2
        return c - h, c + h
    (a0, a1), (b0, b1) = corners(delta), corners(target)
    inter = (torch.minimum(a1, b1) - torch.maximum(a0, b0)).clamp(min=0).prod(-1)
    union = (a1 - a0).prod(-1) + (b1 - b0).prod(-1) - inter
    hull = (torch.maximum(a1, b1) - torch.minimum(a0, b0)).prod(-1)
    return 1 - inter / union + (hull - union) / hull


def face_loss(o, b, cfg, paired=False):
    """Listwise ranking, photograph-level decision, manipulation type and box refinement.
    A manipulated face that was not detected (target -100) still supervises the photograph-level decision."""
    scores, has = torch.cat([o["s"], o["null"][:, None]], 1), b["has_delta"]
    r = torch.arange(len(has), device=has.device)
    d = o["delta"][r, b["target"].clamp(0, cfg.K - 1)]
    box = (F.smooth_l1_loss(d, b["delta"], beta=0.05, reduction="none").sum(-1) + giou_loss(d, b["delta"])) * has
    n_type = (b["ftype"] >= 0).sum().clamp(min=1)
    terms = dict(rank=listwise_loss(scores, b["target"], b["mask"], cfg.LABEL_SMOOTH),
                 photo=F.binary_cross_entropy_with_logits(o["margin"].clamp(-30, 30), b["fake"] * 0.96 + 0.02),
                 type=cfg.W_TYPE * F.cross_entropy(o["type"].flatten(0, 1), b["ftype"].flatten(), ignore_index=-100,
                                                   reduction="sum") / n_type,
                 box=cfg.W_BOX * box.sum() / has.sum().clamp(min=1))
    return sum(terms.values()), {k: v.detach() for k, v in terms.items()}


# ----------------------------------------------------------------------------------------- caption expert
TEXT_VARIANTS = {
    "full": {},
    "no_visual": dict(visual=False),
    "generic_encoder": dict(discriminator=False),
    "no_pairing": {},               # random batches, no pair loss (applied by the training loop)
    "large_encoder": {},            # ELECTRA-large (selected by the run definition)
    "no_swaps": {},                 # observed captions only (applied by the dataset)
}


class CaptionExpert(nn.Module):
    """Grounds manipulated words with a pretrained replaced-token discriminator that also sees the photograph.

    ELECTRA (Clark et al., 2020) is pretrained to recognise words that were substituted in a sentence, which is the
    task posed by manipulated captions. Its input is extended by CLIP tokens of the photograph, of image regions and
    of the detected faces. Outputs: one logit per word piece, and logits for text swap and text attribute editing."""

    def __init__(self, cfg, scene_dim, region_dim, face_dim, visual=True, discriminator=True, large=False):
        super().__init__()
        from transformers import BertConfig, BertModel, ElectraConfig, ElectraForPreTraining
        small = dict(vocab_size=2000, hidden_size=64, num_hidden_layers=1 + large, num_attention_heads=2, intermediate_size=64)
        self.use_visual = visual
        if discriminator:
            net = ElectraForPreTraining(ElectraConfig(embedding_size=64, **small)) if cfg.SMOKE_TEST else \
                ElectraForPreTraining.from_pretrained(cfg.TEXT_LARGE if large else cfg.TEXT_NAME)
            self.encoder, self.word = net.electra, net.discriminator_predictions
        else:
            self.encoder = BertModel(BertConfig(**small), add_pooling_layer=False) if cfg.SMOKE_TEST else \
                BertModel.from_pretrained(cfg.TEXT_BASELINE, add_pooling_layer=False)
            h = self.encoder.config.hidden_size
            self.word = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
        h = self.encoder.config.hidden_size
        if visual:
            self.project = nn.ModuleDict(dict(photo=nn.Linear(scene_dim, h), region=nn.Linear(region_dim, h),
                                              face=nn.Linear(face_dim, h)))
            self.norm = nn.LayerNorm(h)
            self.kind = nn.Parameter(torch.zeros(3, h))
            self.place = nn.Parameter(torch.zeros(cfg.PATCH_GRID ** 2, h))
        self.caption = nn.Sequential(nn.Linear(h + (2 * scene_dim + 1 if visual else 0), h), nn.GELU(), nn.Dropout(0.1),
                                     nn.Linear(h, 2))

    def forward(self, b):
        words, att, kind = self.encoder.get_input_embeddings()(b["ids"]), b["att"], torch.zeros_like(b["ids"])
        B, L = b["ids"].shape
        if self.use_visual:
            img, txt, face = (F.normalize(b[k], dim=-1) for k in ("scene", "txt", "face"))
            region = F.layer_norm(b["region"], b["region"].shape[-1:])
            vis = torch.cat([self.project["photo"](img)[:, None] + self.kind[0],
                             self.project["region"](region) + self.kind[1] + self.place,
                             self.project["face"](face) + self.kind[2]], 1)
            words = torch.cat([words, self.norm(vis).to(words.dtype)], 1)
            att = torch.cat([att, att.new_ones(B, 1 + region.shape[1]), b["mask"].long()], 1)
            kind = torch.cat([kind, kind.new_ones(vis.shape[:2])], 1)
        h = self.encoder(inputs_embeds=words, attention_mask=att, token_type_ids=kind).last_hidden_state
        top = h[:, 0]
        if self.use_visual:
            top = torch.cat([top, img * txt, (img - txt).abs(), (img * txt).sum(-1, keepdim=True)], -1)
        return dict(token=self.word(h[:, :L]).reshape(B, L).float(), sent=self.caption(top).float())


def pair_loss(high, low, weight, margin):
    """Soft margin loss: the manipulated sample must score higher than its authentic counterpart."""
    return (F.softplus(margin - (high - low)) * weight).sum() / weight.sum().clamp(min=1)


def caption_loss(o, b, cfg, paired=True):
    """Word-piece classification, caption-level classification and source pairing."""
    keep = b["lab"] >= 0
    word = F.binary_cross_entropy_with_logits(o["token"], b["lab"].clamp(min=0).float(), reduction="none")
    top, p = torch.logsumexp(o["sent"], -1), b["pair"]
    terms = dict(word=2 * (word * keep).sum() / keep.sum().clamp(min=1),
                 caption=F.binary_cross_entropy_with_logits(o["sent"], b["y"]))
    if paired:
        terms["pair"] = cfg.W_PAIR * pair_loss(top[p[:, 0]], top[p[:, 1]], b["pair_w"], cfg.PAIR_MARGIN)
    return sum(terms.values()), {k: v.detach() for k, v in terms.items()}
