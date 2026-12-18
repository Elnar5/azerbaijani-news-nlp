"""Training helpers: seeding, data loading, dedup. Normalization is imported from inference/text.py
(single source of truth for train and inference)."""
import os, sys, random
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # solution/sentiment/
sys.path.insert(0, os.path.join(ROOT, "inference"))
from text import LABELS, normalize, az_lower  # noqa: E402,F401

SEED = 42
L2I = {l: i for i, l in enumerate(LABELS)}
TARGET = "sentiment"


def seed_everything(seed: int = SEED):
    """Python, NumPy, PYTHONHASHSEED, torch (CPU + CUDA) and cuDNN determinism."""
    random.seed(seed); np.random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_train(path: str) -> pd.DataFrame:
    tr = pd.read_csv(path)
    assert {"id", "title", TARGET} <= set(tr.columns), tr.columns
    assert set(tr[TARGET]) <= set(LABELS), set(tr[TARGET])
    return tr


def full_train(tr: pd.DataFrame) -> pd.DataFrame:
    """Final training set: all rows, deduplicated by title (first occurrence kept)."""
    return tr.drop_duplicates("title").reset_index(drop=True)
