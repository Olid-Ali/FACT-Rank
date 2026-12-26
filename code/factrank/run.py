"""Entry point of the distributed workers.

    torchrun --standalone --nproc_per_node=2 -m factrank.run --stage {features,train,robustness}
"""
import argparse
import warnings

from . import common as C
from .config import Config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["features", "train", "robustness"], required=True)
    stage = ap.parse_args().stage
    warnings.filterwarnings("ignore", category=FutureWarning)
    for message in ("Grad strides do not match", "barrier", "Specified kernel cache directory"):
        warnings.filterwarnings("ignore", message=message)
    C.init_distributed()
    cfg = Config.load()
    if stage == "features":
        from .features import run
    elif stage == "train":
        from .engine import run
    else:
        from .pipeline import run
    run(cfg)
    C.barrier()
    if C.dist.is_initialized():
        C.dist.destroy_process_group()


if __name__ == "__main__":
    main()
