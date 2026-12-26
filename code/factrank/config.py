"""Experiment configuration.

All settings are defined here. The active configuration is stored as ``<OUT>/config.json`` and read by the
distributed workers through the environment variable ``FACT_CFG``.
"""
import json
import os
from dataclasses import asdict, dataclass, field
from typing import List


@dataclass
class Config:
    # ---- Paths ---------------------------------------------------------------------------------
    OUT: str = "/kaggle/working/factrank_out"      # predictions, checkpoints, tables and figures
    WORK: str = "/kaggle/temp/factrank_work"       # archives and feature caches (not kept)
    DATA_ROOT: str = ""                            # local copy of DGM4; empty = Hugging Face Hub
    HF_REPO: str = "rshaojimmy/DGM4"
    ARCHIVES: List[str] = field(default_factory=lambda: [
        "manipulation/HFGI.zip", "manipulation/StyleCLIP.zip", "manipulation/infoswap.zip",
        "manipulation/simswap.zip", "origin/bbc.zip", "origin/guardian.zip", "origin/usa_today.zip",
        "origin/washington_post.zip"])

    # ---- Face proposals ------------------------------------------------------------------------
    K: int = 8                                     # maximum number of proposals per image
    MTCNN_THRESHOLDS: List[float] = field(default_factory=lambda: [0.6, 0.7, 0.6])
    MTCNN_MIN_FACE: int = 20
    DET_MAX_SIDE: int = 800                        # longer images are resized for detection only
    MATCH_IOU: float = 0.5                         # minimum overlap between a positive proposal and the annotation

    # ---- Networks ------------------------------------------------------------------------------
    CLIP_NAME: str = "openai/clip-vit-base-patch16"          # face and photograph embeddings of the face expert
    SCENE_NAME: str = "openai/clip-vit-large-patch14"        # photograph, region and caption embeddings of the caption expert
    CNN_NAME: str = "tf_efficientnetv2_b3.in21k_ft_in1k"
    TEXT_NAME: str = "google/electra-base-discriminator"
    TEXT_LARGE: str = "google/electra-large-discriminator"   # candidate encoder of the caption expert
    TEXT_BASELINE: str = "bert-base-uncased"       # encoder used in the ablation study
    CROP: int = 160                                # side length of a face crop in pixels
    CONTEXT: float = 1.6                           # crop side relative to the face box (includes the blending border)
    CLIP_CONTEXT: float = 1.3
    PATCH_GRID: int = 5                            # region tokens: CLIP patch tokens pooled to PATCH_GRID x PATCH_GRID
    D: int = 256

    # ---- Training of the face expert -----------------------------------------------------------
    EPOCHS: int = 5
    BS: int = 64                                   # images per GPU (about 170 face crops)
    LR: float = 3e-4
    LR_CNN: float = 2e-4
    WD: float = 0.05
    WARMUP: float = 0.05
    LABEL_SMOOTH: float = 0.05
    DROP_PATH: float = 0.2
    EMA: float = 0.999
    CLIP_GRAD: float = 1.0
    W_TYPE: float = 0.5
    W_BOX: float = 1.0
    BOX_JITTER: float = 0.05

    # ---- Training of the caption expert --------------------------------------------------------
    TEXT_EPOCHS: int = 6
    TEXT_BS: int = 64
    LARGE_EPOCHS: int = 3                          # schedule of the large encoder
    LARGE_BS: int = 32                             # micro-batch per GPU of the large encoder
    LARGE_ACCUM: int = 2                           # gradient accumulation: effective batch size as for the base encoder
    LARGE_LR: float = 2e-5
    TEXT_LR: float = 2.5e-5                        # learning rate of the last encoder layer
    TEXT_LAYER_DECAY: float = 0.9                  # factor per layer towards the embeddings
    TEXT_LR_HEAD: float = 2e-4
    TEXT_WARMUP: float = 0.1
    TEXT_WD: float = 0.01
    MAX_WORDS: int = 50
    W_PAIR: float = 0.5                            # weight and margin of the source-pair loss
    PAIR_MARGIN: float = 2.0
    P_SWAP: float = 0.3                            # probability of replacing an authentic caption by a synthetic swap
    SWAP_MIN_COUNT: int = 20                       # minimum frequency of a word in the estimation of the labelling rule

    # ---- Experiment plan -----------------------------------------------------------------------
    SEEDS: List[int] = field(default_factory=lambda: [42, 43, 44])
    CTRL_FRACTION: float = 0.25                    # share of the training news items used in controlled experiments
    CTRL_EPOCHS: int = 4
    STABILITY_MARGIN: float = 2.0                  # tolerance of the check after the first epoch of a final caption model
    ROBUST_PHOTOS: int = 2000                      # test photographs of the robustness experiment
    ABLATION_SEEDS: int = 2
    GENERALISATION_SEEDS: int = 2
    BOOTSTRAP: int = 2000

    # ---- System --------------------------------------------------------------------------------
    NUM_WORKERS: int = 2                           # data-loading processes per GPU
    PREFETCH: int = 4
    DET_BS: int = 32
    CLIP_BS: int = 48
    HOURS: float = 11.2                            # wall-clock budget, measured from the first notebook cell
    SMOKE_TEST: bool = False                       # small random networks for software tests without a GPU

    @staticmethod
    def smoke_test(**paths):
        """Reduced configuration that exercises the complete pipeline on synthetic data without a GPU."""
        return Config(SMOKE_TEST=True, CNN_NAME="resnet10t", CROP=64, D=32, EPOCHS=2, TEXT_EPOCHS=2, LARGE_EPOCHS=2,
                      CTRL_EPOCHS=1, CTRL_FRACTION=0.5, BS=12, TEXT_BS=12, LARGE_BS=6, ROBUST_PHOTOS=16, NUM_WORKERS=1,
                      PREFETCH=2, SEEDS=[42, 43], ABLATION_SEEDS=2, GENERALISATION_SEEDS=1, BOOTSTRAP=100, DET_BS=8,
                      CLIP_BS=8, EMA=0.9, SWAP_MIN_COUNT=2, **paths)

    def save(self):
        os.makedirs(self.OUT, exist_ok=True)
        with open(os.path.join(self.OUT, "config.json"), "w") as f:
            json.dump(asdict(self), f, indent=2)

    @staticmethod
    def load(path=None):
        with open(path or os.environ["FACT_CFG"]) as f:
            return Config(**json.load(f))

    def out(self, *parts):
        path = os.path.join(self.OUT, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def work(self, *parts):
        path = os.path.join(self.WORK, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path
