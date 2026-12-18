"""Text normalization shared by training (train/) and inference (inference/predict.py).
Single source of truth: the TF-IDF models are trained and served with exactly this function.
Transformers get the raw title (their own tokenizer)."""
import re

LABELS = ["Neqativ", "Neytral", "Pozitiv"]   # fixed class order of every model's probability columns

_NOISE = r"\b(video|foto|fotolar|fotosessiya|siyahı|açıqlama|yenilənib|видео|фото)\b"


def az_lower(s: str) -> str:
    """Azerbaijani/Turkish casing: İ -> i, I -> ı (str.lower() gets these wrong)."""
    return str(s).replace("İ", "i").replace("I", "ı").lower()


def normalize(s: str) -> str:
    """Lower-case (Azerbaijani rules), drop media tags (VİDEO, FOTO, ...), quotes and dash/colon separators."""
    s = az_lower(s)
    s = re.sub(_NOISE, " ", s)
    s = re.sub(r"[\"“”«»„'`’]", " ", s)
    s = re.sub(r"[+\-–—|:]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()
