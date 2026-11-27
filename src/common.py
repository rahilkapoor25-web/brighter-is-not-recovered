"""Shared helpers: config loading, seeding, paths."""
import os, random
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
WORK = os.path.join(ROOT, "work")          # git-ignored: prepared GT files


def load_config(path=None):
    path = path or os.path.join(ROOT, "configs", "settings.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed):
    """Fix every random number generator we use and print the seed so it lands in the logs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    print(f"[seed] {seed}")


def ensure_dirs():
    for d in ["tables", "figures", "logs", "detections"]:
        os.makedirs(os.path.join(RESULTS, d), exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
