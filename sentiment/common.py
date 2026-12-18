"""Shared helpers: seeding, text normalization, leak-free time-based split, external-data cleaning."""
import os, re, random
import numpy as np
import pandas as pd

SEED = 42
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OOF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oof")
SUBS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "subs")
VAL_QUANTILE = 0.80  # last 20% of train ids = validation (train/test come from different days)


def seed_everything(seed: int = SEED):
    random.seed(seed); np.random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


_NOISE = r"\b(video|foto|fotolar|fotosessiya|siyahı|açıqlama|yenilənib|видео|фото)\b"


def az_lower(s: str) -> str:
    # Azerbaijani/Turkish casing: İ -> i, I -> ı (str.lower() gets these wrong)
    return str(s).replace("İ", "i").replace("I", "ı").lower()


def normalize(s: str) -> str:
    """Normalization for TF-IDF style models (transformers get the raw title)."""
    s = az_lower(s)
    s = re.sub(_NOISE, " ", s)
    s = re.sub(r"[\"“”«»„'`’]", " ", s)
    s = re.sub(r"[+\-–—|:]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load():
    tr = pd.read_csv(os.path.join(DATA, "train.csv"))
    te = pd.read_csv(os.path.join(DATA, "test.csv"))
    return tr, te


def time_split(tr: pd.DataFrame):
    """Leak-free validation: split by id (time proxy), dedup titles, drop val titles seen in train part."""
    cut = tr.id.quantile(VAL_QUANTILE)
    a = tr[tr.id <= cut].drop_duplicates("title").reset_index(drop=True)
    b = tr[tr.id > cut].drop_duplicates("title")
    b = b[~b.title.isin(set(a.title))].reset_index(drop=True)
    return a, b


NOVEL_SIM = 0.6  # val title is "novel" if its max cosine to the train part is below this


def max_sim_to_train(train_part: pd.DataFrame, val: pd.DataFrame, chunk: int = 256):
    """Max cosine similarity of each val title to any train-part title, char_wb(3,5) TF-IDF fitted on the
    train part ONLY (val is only transformed). Rows are L2-normalized, so dot product = cosine."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))  # sklearn defaults on raw titles
    Xa = v.fit_transform(train_part.title.astype(str)).T.tocsr()
    Xb = v.transform(val.title.astype(str)).tocsr()
    return np.concatenate([(Xb[i:i + chunk] @ Xa).max(axis=1).toarray().ravel()
                           for i in range(0, Xb.shape[0], chunk)])


def val_novel(train_part: pd.DataFrame, val: pd.DataFrame, thr: float = NOVEL_SIM):
    """Novelty mask for the PRIMARY metric ("novel F1" = macro F1 on val titles with max cosine < thr).
    Plain val F1 is inflated by near-duplicates: ~49% of val titles have a train-part twin with cosine >=0.8.
    Computed ONLY from train_part + val; no test data or test statistics are used.
    Returns (mask, sim)."""
    sim = max_sim_to_train(train_part, val)
    return sim < thr, sim


def full_train(tr: pd.DataFrame):
    return tr.drop_duplicates("title").reset_index(drop=True)


def clean_external(ext: pd.DataFrame, test: pd.DataFrame, col: str = "title") -> pd.DataFrame:
    """Constraint: remove every headline that also appears in test.csv from external data (exact + normalized match)."""
    test_raw = set(test.title.astype(str).str.strip())
    test_norm = set(test.title.map(normalize))
    keep = ~ext[col].astype(str).str.strip().isin(test_raw) & ~ext[col].map(normalize).isin(test_norm)
    print(f"external data: removed {(~keep).sum()} rows overlapping test.csv")
    return ext[keep].reset_index(drop=True)


LABELS = ["Neqativ", "Neytral", "Pozitiv"]          # fixed class order everywhere
L2I = {l: i for i, l in enumerate(LABELS)}
TARGET = "sentiment"
