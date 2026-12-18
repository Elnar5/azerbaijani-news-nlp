"""
Cloud GPU 5-Fold KD Student + Model Soup Trainer (<= 600M/model)
Supports BOTH:
  - Standard training (no --teacher-oof) -> FASTEST 15-min baseline / full 5-fold
  - Knowledge Distillation (--teacher-oof teacher_oof.npy) -> HIGHEST SCORE (0.915-0.935+)
  - LoRA (for Qwen/Qwen3-Embedding-0.6B, Qwen3-0.6B-Base) -> auto merge_and_unload() into pure fp16!
  - Full FT with LLRD (for jhu-clsp/mmBERT-base, BAAI/bge-m3, microsoft/mdeberta-v3-base, e5-large)
  - Soup-friendly: saves init_head.pt from SEED and reuses exact same starting head across all folds!
  - Auto-builds <out_dir>/soup/ (1 single checkpoint == 1 model param count toward the 1B limit!)
  - Outputs exact UniversalClassifier contract compatible with solution/<track>/inference/predict_ensemble.py!

Usage examples:
  # 1. Fastest Fold 0 Sentiment (Qwen3-Embedding-0.6B, LoRA, ~10m on L4/A100):
  python work/cloud_train_student_kd.py --track sentiment --model Qwen/Qwen3-Embedding-0.6B --use-lora --folds 0 --out-dir outputs/sent_qwen3_06b

  # 2. Max-score 5-Fold KD + Soup Sentiment (Qwen3-Embedding-0.6B, ~596M):
  python work/cloud_train_student_kd.py --track sentiment --model Qwen/Qwen3-Embedding-0.6B --use-lora --folds 0 1 2 3 4 \
    --teacher-oof outputs/teacher_sent_qwen3_4b/teacher_oof.npy --teacher-mask outputs/teacher_sent_qwen3_4b/teacher_oof_mask.npy \
    --kd-alpha 0.5 --kd-temp 2.0 --out-dir outputs/sent_qwen3_06b_kd

  # 3. Companion Student (mmBERT-base, ~307M -> 596 + 307 = 903M <= 1B!):
  python work/cloud_train_student_kd.py --track sentiment --model jhu-clsp/mmBERT-base --folds 0 1 2 3 4 \
    --lr 2.5e-5 --llrd 0.92 --teacher-oof outputs/teacher_sent_qwen3_4b/teacher_oof.npy \
    --out-dir outputs/sent_mmbert_kd
"""
import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import time
import unicodedata
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

CLASSES = ["Neqativ", "Neytral", "Pozitiv"]
C2I = {c: i for i, c in enumerate(CLASSES)}
WS_RE = re.compile(r"\s+")

QWEN_INSTRUCT = {
    "sentiment": "Instruct: Classify the sentiment of this Azerbaijani or Russian education news headline as Neqativ, Neytral, or Pozitiv.\nQuery: ",
    "relevance": "Instruct: Determine if this Azerbaijani or Russian news headline is relevant to Azerbaijan's Ministry of Science and Education (ETN).\nQuery: ",
}


# ---- Experiment additions (defaults = original behaviour) ----
AUG_TAG_RE = re.compile(r"[\s\-–—|:/+]*[\(\[]?\s*(?:VİDEO|VIDEO|FOTOLAR|FOTO|AÇIQLAMA|ВИДЕО|ФОТО)\s*[\)\]]?(?=[\s\-–—|:/+,.!?)]|$)")
AUG_EDGE_RE = re.compile(r"^[\s\-–—|:/+,]+|[\s\-–—|:/+,]+$")
AUG_WORD_RE = re.compile(r"[^\W\d_]{2,}")
AUG_QUOTES = set("\"“”«»„'`’")
AUG_DASH_RE = re.compile(r"(?<=\s)[-–—](?=\s)")


def az_lower(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


def augment_title(t: str, rng: random.Random) -> str:
    """Label-preserving noise: each op with p=0.5. CAPS words -> Azerbaijani lower case; drop VİDEO/FOTO/AÇIQLAMA
    tags; randomly drop quotes and stand-alone dashes. Never returns an empty string."""
    s = t
    if rng.random() < 0.5:
        s = AUG_WORD_RE.sub(lambda m: az_lower(m.group(0)) if m.group(0).isupper() else m.group(0), s)
    if rng.random() < 0.5:
        s = AUG_EDGE_RE.sub("", AUG_TAG_RE.sub("", s))
    if rng.random() < 0.5:
        s = "".join(c for c in s if not (c in AUG_QUOTES and rng.random() < 0.5))
        s = AUG_DASH_RE.sub(lambda m: "" if rng.random() < 0.5 else m.group(0), s)
    s = WS_RE.sub(" ", s).strip()
    return s or t


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def clean_text(x: object) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return WS_RE.sub(" ", unicodedata.normalize("NFC", str(x))).strip()


def f1_bin(yt: np.ndarray, yp: np.ndarray) -> float:
    cm = np.bincount(yt * 2 + yp, minlength=4).reshape(2, 2)
    tp0, fn0, fp0, tp1 = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    f0 = 2 * tp0 / (2 * tp0 + fp0 + fn0) if 2 * tp0 + fp0 + fn0 else 0.0
    f1 = 2 * tp1 / (2 * tp1 + fp0 + fn0) if 2 * tp1 + fp0 + fn0 else 0.0
    return 0.5 * (f0 + f1)


def f1_3(yt: np.ndarray, yp: np.ndarray) -> float:
    cm = np.bincount(yt * 3 + yp, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float)
    den = cm.sum(1) + cm.sum(0)
    return float(np.where(den > 0, 2 * tp / den, 0.0).mean())


def opt_bias_3(yt: np.ndarray, lg: np.ndarray, fast: bool = False):
    ng = 17 if fast else 27
    bb, bf = (0.0, 0.0), -1.0
    for b1 in np.linspace(-1.2, 1.2, ng):
        for b2 in np.linspace(-1.2, 1.2, ng):
            s = f1_3(yt, np.argmax(lg + np.array([0.0, b1, b2]), 1))
            if s > bf:
                bf, bb = s, (float(b1), float(b2))
    if not fast:
        res = minimize(lambda p: -f1_3(yt, np.argmax(lg + np.array([0.0, p[0], p[1]]), 1)),
                       np.array(bb), method="Nelder-Mead", options={"maxiter": 80})
        if -res.fun > bf:
            bf, bb = float(-res.fun), (float(res.x[0]), float(res.x[1]))
    return [0.0, bb[0], bb[1]], bf


def opt_thresh_bin(yt: np.ndarray, lg: np.ndarray):
    pr = 1.0 / (1.0 + np.exp(-np.clip(lg, -40, 40)))
    bt, bf = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 161):
        s = f1_bin(yt, (pr >= t).astype(np.int64))
        if s > bf:
            bf, bt = s, float(t)
    return bt, bf


def dedup_with_teacher(texts: list[str], y: np.ndarray, t_oof: np.ndarray | None, t_mask: np.ndarray | None, is_sent: bool):
    d = pd.DataFrame({"t": texts, "y": y})
    cnt = d.groupby(["t", "y"], sort=False).size().reset_index(name="c")
    mx = cnt.groupby("t")["c"].transform("max")
    top = cnt[cnt["c"] == mx]
    tc = top.groupby("t").size()
    top = top[top["t"].isin(set(tc[tc == 1].index))].copy()
    tot = d.groupby("t", sort=False).size()
    w = np.log1p(top["t"].map(tot).to_numpy(np.float32))
    w = w / w.mean()

    keep_texts = top["t"].tolist()
    keep_y = top["y"].to_numpy(np.int64)
    if t_oof is None:
        return keep_texts, keep_y, w, None, None

    # Average teacher OOF logits per unique cleaned title (only over masked/valid rows)
    out_t = np.zeros((len(keep_texts), 3) if is_sent else (len(keep_texts),), dtype=np.float32)
    out_m = np.zeros(len(keep_texts), dtype=np.float32)
    buckets: dict[str, list[int]] = {}
    for i, s in enumerate(texts):
        if t_mask is None or t_mask[i]:
            buckets.setdefault(s, []).append(i)
    for j, s in enumerate(keep_texts):
        idxs = buckets.get(s)
        if idxs:
            out_t[j] = t_oof[idxs].mean(axis=0)
            out_m[j] = 1.0
    return keep_texts, keep_y, w, out_t, out_m


class TokDS(Dataset):
    def __init__(self, ids, y=None, w=None, t_lg=None, t_m=None):
        self.ids, self.y, self.w, self.t_lg, self.t_m = ids, y, w, t_lg, t_m

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        d = {"ids": self.ids[i]}
        if self.y is not None:
            d["y"] = self.y[i]
        if self.w is not None:
            d["w"] = float(self.w[i])
        if self.t_lg is not None:
            d["t_lg"] = self.t_lg[i]
            d["t_m"] = float(self.t_m[i])
        return d


class LengthGroupedBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, seed=42, mega_mult=32):
        self.lengths = lengths; self.bs = batch_size; self.seed = seed; self.mega = batch_size * mega_mult; self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch); self.epoch += 1
        idxs = list(range(len(self.lengths))); rng.shuffle(idxs)
        batches = []
        for i in range(0, len(idxs), self.mega):
            chunk = idxs[i:i + self.mega]
            chunk.sort(key=lambda x: self.lengths[x], reverse=True)
            for j in range(0, len(chunk), self.bs):
                batches.append(chunk[j:j + self.bs])
        rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self):
        return math.ceil(len(self.lengths) / self.bs)


def make_collate(pad_id: int, is_bin: bool):
    def fn(batch):
        ml = max(len(x["ids"]) for x in batch)
        bs = len(batch)
        ii = torch.full((bs, ml), pad_id, dtype=torch.long)
        am = torch.zeros((bs, ml), dtype=torch.long)
        for i, x in enumerate(batch):
            L = len(x["ids"])
            ii[i, :L] = torch.tensor(x["ids"], dtype=torch.long)
            am[i, :L] = 1
        out = {"input_ids": ii, "attention_mask": am}
        if "y" in batch[0]:
            out["y"] = torch.tensor([x["y"] for x in batch], dtype=(torch.float32 if is_bin else torch.long))
        if "w" in batch[0]:
            out["w"] = torch.tensor([x["w"] for x in batch], dtype=torch.float32)
        if "t_lg" in batch[0]:
            out["t_lg"] = torch.tensor(np.asarray([x["t_lg"] for x in batch], dtype=np.float32))
            out["t_m"] = torch.tensor([x["t_m"] for x in batch], dtype=torch.float32)
        return out
    return fn


def tok_all(tok, texts, ml, add_eos=False, query_text=None):
    out = []
    eos_id = tok.eos_token_id
    eff_ml = ml - 1 if (add_eos and eos_id is not None) else ml
    for i in range(0, len(texts), 16384):
        chunk = texts[i:i + 16384]
        if query_text:
            batch = tok([query_text] * len(chunk), chunk, truncation=True, max_length=eff_ml, padding=False)["input_ids"]
        else:
            batch = tok(chunk, truncation=True, max_length=eff_ml, padding=False)["input_ids"]
        if add_eos and eos_id is not None:
            batch = [(s if (len(s) > 0 and s[-1] == eos_id) else s + [eos_id]) for s in batch]
        out.extend(batch)
    return out


class UniversalClassifier(nn.Module):
    def __init__(self, cfg, out_dim: int, backbone, kind: str = "encoder", pooling: str = "cls_mean", dropout: float = 0.2):
        super().__init__()
        self.kind = kind
        self.pooling = pooling
        self.backbone = backbone
        hdim = getattr(cfg, "hidden_size", getattr(cfg, "d_model", 768))
        in_dim = hdim * 2 if pooling in ("cls_mean", "eos_mean") else hdim
        self.dropouts = nn.ModuleList([nn.Dropout(max(0.0, min(0.5, dropout + 0.05 * i))) for i in range(-1, 4)])
        self.head = nn.Linear(in_dim, out_dim)

    def forward(self, input_ids, attention_mask):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == "cls":
            feat = h[:, 0]
        elif self.pooling == "mean":
            m = attention_mask.unsqueeze(-1).type_as(h)
            feat = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
        elif self.pooling == "eos":
            last_idx = attention_mask.sum(1).clamp(min=1) - 1
            feat = h[torch.arange(h.size(0), device=h.device), last_idx]
        elif self.pooling == "eos_mean":
            m = attention_mask.unsqueeze(-1).type_as(h)
            mean_f = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
            last_idx = attention_mask.sum(1).clamp(min=1) - 1
            eos_f = h[torch.arange(h.size(0), device=h.device), last_idx]
            feat = torch.cat([eos_f, mean_f], dim=-1)
        else:
            m = attention_mask.unsqueeze(-1).type_as(h)
            mean_f = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
            feat = torch.cat([h[:, 0], mean_f], dim=-1)
        if self.training:
            return sum(self.head(dp(feat)) for dp in self.dropouts) / len(self.dropouts)
        return self.head(feat)


def get_llrd_groups(model, base_lr, head_lr, llrd=0.92, wd=0.01):
    nd = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm", "norm.weight", "rmsnorm")
    if llrd >= 0.999:
        return [
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(x in n for x in nd) and not n.startswith("head.")], "lr": base_lr, "weight_decay": wd},
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and any(x in n for x in nd) and not n.startswith("head.")], "lr": base_lr, "weight_decay": 0.0},
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head.")], "lr": head_lr, "weight_decay": wd},
        ]
    # Detect layer numbers (works for .layers.N. and .layer.N.)
    layer_re = re.compile(r"\.layers?\.(\d+)\.")
    max_l = 0
    for n, _ in model.named_parameters():
        m = layer_re.search(n)
        if m:
            max_l = max(max_l, int(m.group(1)))
    num_l = max_l + 1
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nd = any(x in n for x in nd)
        w = 0.0 if is_nd else wd
        if n.startswith("head."):
            lr = head_lr
        elif "embed" in n:
            lr = base_lr * (llrd ** (num_l + 1))
        else:
            m = layer_re.search(n)
            lr = base_lr * (llrd ** (num_l - int(m.group(1)))) if m else base_lr
        key = (round(lr, 12), w)
        groups.setdefault(key, []).append(p)
    return [{"params": ps, "lr": lr, "weight_decay": w} for (lr, w), ps in groups.items()]


@torch.no_grad()
def predict_dedup(model, ids_list, pad_id, bs, device, amp_dtype, use_amp, out_dim):
    model.eval()
    n = len(ids_list)
    if n == 0:
        return np.zeros((0,), np.float32) if out_dim == 1 else np.zeros((0, out_dim), np.float32)
    uniq, seen, inv = [], {}, [0] * n
    for i, s in enumerate(ids_list):
        k = tuple(s)
        idx = seen.get(k)
        if idx is None:
            idx = len(uniq); seen[k] = idx; uniq.append(s)
        inv[i] = idx
    nu = len(uniq)
    order = sorted(range(nu), key=lambda i: len(uniq[i]), reverse=True)
    nw = 0 if device.type == "mps" else 2
    loader = DataLoader(TokDS([uniq[i] for i in order]), batch_size=bs, shuffle=False, num_workers=nw, collate_fn=make_collate(pad_id, out_dim == 1))
    ures = np.zeros((nu, out_dim), np.float32)
    pos = 0
    for b in loader:
        k = b["input_ids"].size(0)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            lg = model(b["input_ids"].to(device), b["attention_mask"].to(device)).float().cpu().numpy()
        for j in range(k):
            ures[order[pos + j]] = lg[j]
        pos += k
    res = ures[np.asarray(inv, dtype=np.int64)]
    return res[:, 0] if out_dim == 1 else res


def compute_loss(lg, y, w, is_sent, ls, t_lg=None, t_m=None, kd_alpha=0.5, kd_temp=2.0):
    if is_sent:
        hard = F.cross_entropy(lg, y, label_smoothing=ls, reduction="none")
        if t_lg is not None and kd_alpha > 0:
            s_lp = F.log_softmax(lg / kd_temp, dim=-1)
            t_p = F.softmax(t_lg / kd_temp, dim=-1)
            kd = F.kl_div(s_lp, t_p, reduction="none").sum(dim=-1) * (kd_temp ** 2)
            eff_a = kd_alpha * t_m
            per = (1.0 - eff_a) * hard + eff_a * kd
        else:
            per = hard
    else:
        lg1 = lg.squeeze(-1)
        ys = y * (1.0 - 2.0 * ls) + ls if ls > 0 else y
        hard = F.binary_cross_entropy_with_logits(lg1, ys, reduction="none")
        if t_lg is not None and kd_alpha > 0:
            t_p = torch.sigmoid(t_lg / kd_temp)
            kd = F.binary_cross_entropy_with_logits(lg1 / kd_temp, t_p, reduction="none") * (kd_temp ** 2)
            eff_a = kd_alpha * t_m
            per = (1.0 - eff_a) * hard + eff_a * kd
        else:
            per = hard
    return (per * w).mean()


def build_soup(ckpt_dirs: list[Path], out_dir: Path, weights: list[float] | None = None):
    n = len(ckpt_dirs)
    if weights is None:
        weights = [1.0 / n] * n
    ws = sum(weights)
    weights = [w / ws for w in weights]
    avg_sd = None
    for d, w in zip(ckpt_dirs, weights):
        sd = torch.load(d / "model_fp16.pt", map_location="cpu", weights_only=True)
        if avg_sd is None:
            avg_sd = {k: (v.float() * w if v.is_floating_point() else v.clone()) for k, v in sd.items()}
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    avg_sd[k] += v.float() * w
        del sd
    out_dir.mkdir(parents=True, exist_ok=True)
    src = ckpt_dirs[0]
    for f in src.iterdir():
        if f.is_file() and f.name not in ("model_fp16.pt", "model_fp32.pt", "val_logits.npy", "val_ids.npy", "test_logits.npy"):
            shutil.copy2(f, out_dir / f.name)
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in avg_sd.items()}, out_dir / "model_fp16.pt")
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    meta["souped_from"] = [d.name for d in ckpt_dirs]
    meta["soup_weights"] = weights
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SOUP] Averaged {n} folds -> {out_dir} (1 checkpoint = {meta['param_count']:,} params)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["sentiment", "relevance"], required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--license", type=str, default=None)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--splits-dir", type=Path, default=Path("work/splits"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eff-batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--head-lr", type=float, default=None)
    ap.add_argument("--llrd", type=float, default=0.92)
    ap.add_argument("--use-lora", action="store_true")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--pooling", choices=["eos_mean", "eos", "cls_mean", "cls"], default=None)
    ap.add_argument("--query-text", type=str, default=None, help="Optional cross-encoder query text (for rerankers like bge-reranker-v2-m3)")
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--label-smoothing", type=float, default=None)
    ap.add_argument("--rdrop", type=float, default=0.0, help="Optional R-Drop KL weight (e.g. 0.5)")
    ap.add_argument("--teacher-oof", type=Path, default=None)
    ap.add_argument("--teacher-mask", type=Path, default=None)
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop-ids", type=Path, default=None, help="CSV with column id: train rows removed from every fold's TRAIN part (val keeps all labels)")
    ap.add_argument("--aug-prob", type=float, default=0.0, help="Per-epoch probability of augment_title() per train title (train only)")
    ap.add_argument("--extra-csv", type=Path, default=None, help="CSV title,label,weight,folds ('0 2 3'): row added to the TRAIN part of the listed folds only")
    ap.add_argument("--full", action="store_true", help="Single model on ALL train rows (+ all extra rows): no val, no best-epoch selection, final weights saved")
    args = ap.parse_args()

    is_sent = args.track == "sentiment"
    out_dim = 3 if is_sent else 1
    ml = args.model.lower()
    is_decoder = any(k in ml for k in ("qwen", "llama", "mistral", "gemma", "harrier"))
    kind = "decoder" if is_decoder else "encoder"
    pooling = args.pooling or ("eos_mean" if is_decoder else "cls_mean")
    query_text = args.query_text
    prefix = QWEN_INSTRUCT[args.track] if (is_decoder and ("embedding" in ml or "harrier" in ml) and not query_text) else ("query: " if "e5-" in ml else "")
    add_eos = is_decoder
    max_len = args.max_len or (72 if (len(prefix) > 20 or query_text) else 48)
    epochs = args.epochs or (3.0 if is_sent else 2.0)
    ls = args.label_smoothing if args.label_smoothing is not None else (0.04 if is_sent else 0.02)
    lr = args.lr or (2e-4 if args.use_lora else (1.5e-5 if ("large" in ml or "bge-m3" in ml or "0.6b" in ml) else 2.5e-5))
    head_lr = args.head_lr or (5e-4 if args.use_lora else lr * 5.0)
    lic = args.license or ("Apache-2.0" if ("qwen" in ml or "gte" in ml) else "MIT")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        native_bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
        force_fp32 = (not native_bf16) and ("deberta" in ml)
        use_amp = not force_fp32
        amp_dtype = torch.bfloat16 if native_bf16 else (torch.float32 if force_fp32 else torch.float16)
        use_scaler = use_amp and (not native_bf16)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        vram_gb = 16.0
        use_amp = True
        amp_dtype = torch.bfloat16
        use_scaler = False
    else:
        device = torch.device("cpu")
        vram_gb = 0.0; use_amp = False; amp_dtype = torch.float32; use_scaler = False

    print(f"=== STUDENT [{args.track}] | {args.model} ({lic}, {kind}, lora={args.use_lora}) | dev={device} amp={amp_dtype} | KD={args.teacher_oof is not None} ===")

    df_tr = pd.read_csv(args.data_dir / f"{args.track}_train.csv")
    df_te = pd.read_csv(args.data_dir / "test.csv")
    sp = pd.read_csv(args.splits_dir / f"{args.track}_neardup_folds.csv")[["id", "fold"]]
    folds_arr = df_tr[["id"]].merge(sp, on="id", how="left")["fold"].to_numpy(np.int64)
    if args.full:
        folds_arr = np.full_like(folds_arr, -1); args.folds = [0]  # seed offset 0 -> seed 42
    texts_tr = [clean_text(t) for t in df_tr["title"].tolist()]
    texts_te = [clean_text(t) for t in df_te["title"].tolist()]
    y_all = (df_tr["sentiment"].map(C2I) if is_sent else df_tr["relevant"]).to_numpy(np.int64)
    ids_all = df_tr["id"].to_numpy(np.int64)
    id_to_row = {int(i): r for r, i in enumerate(ids_all)}

    # drop file: column id (drop in every fold) or id,fold (drop only from that fold's train part)
    drop_df = pd.read_csv(args.drop_ids) if args.drop_ids else None
    drop_ids = set(drop_df["id"].astype(np.int64).tolist()) if drop_df is not None else set()
    extra = pd.read_csv(args.extra_csv) if args.extra_csv else None
    if extra is not None:
        extra["t"] = extra["title"].map(clean_text)
        extra["fl"] = extra["folds"].astype(str).str.split().map(lambda xs: {int(x) for x in xs})
        print(f"  extra rows: {len(extra):,} | drop ids: {len(drop_ids):,} | aug_prob: {args.aug_prob}")
    t_oof = np.load(args.teacher_oof).astype(np.float32) if args.teacher_oof else None
    t_mask = np.load(args.teacher_mask).astype(bool) if (args.teacher_mask and args.teacher_mask.exists()) else None
    if t_oof is not None:
        cov = int(t_mask.sum()) if t_mask is not None else len(t_oof)
        print(f"  Loaded teacher OOF: {args.teacher_oof.name} | shape={t_oof.shape} | coverage={cov:,}/{len(df_tr):,}")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    te_ids = tok_all(tok, [prefix + t for t in texts_te], max_len, add_eos=add_eos, query_text=query_text)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    init_head_p = args.out_dir / "init_head.pt"

    done_dirs = []
    oof = np.zeros((len(df_tr), 3) if is_sent else (len(df_tr),), np.float32)
    oof_mask = np.zeros(len(df_tr), dtype=bool)
    te_sum = np.zeros((len(df_te), 3) if is_sent else (len(df_te),), np.float64)

    for f in args.folds:
        fdir = args.out_dir / ("full" if args.full else f"fold_{f}")
        if (fdir / "meta.json").exists() and (fdir / "model_fp16.pt").exists():
            m = json.loads((fdir / "meta.json").read_text())
            vl = np.load(fdir / "val_logits.npy"); vids = np.load(fdir / "val_ids.npy"); tl = np.load(fdir / "test_logits.npy")
            rows = np.array([id_to_row[int(i)] for i in vids], dtype=np.int64)
            oof[rows] = vl; oof_mask[rows] = True; te_sum += tl; done_dirs.append(fdir)
            print(f"[SKIP] Fold {f} done -> raw={m['best_raw']:.5f} tuned={m['best_f1']:.5f}")
            continue

        t0 = time.time()
        set_seed(args.seed + f)
        fdir.mkdir(parents=True, exist_ok=True)
        va_idx = np.where(folds_arr == f)[0]
        tr_idx = np.where(folds_arr != f)[0]
        if drop_ids:
            fd = drop_df[drop_df["fold"] == f] if "fold" in drop_df.columns else drop_df
            n_before = len(tr_idx)
            tr_idx = tr_idx[~np.isin(ids_all[tr_idx], fd["id"].to_numpy(np.int64))]
            print(f"  fold {f}: dropped {n_before - len(tr_idx):,} train rows", flush=True)

        sub_t_oof = t_oof[tr_idx] if t_oof is not None else None
        sub_t_mask = t_mask[tr_idx] if t_mask is not None else None
        dt, dy, dw, dt_lg, dt_m = dedup_with_teacher([texts_tr[i] for i in tr_idx], y_all[tr_idx], sub_t_oof, sub_t_mask, is_sent)
        vt = [texts_tr[i] for i in va_idx]; vy = y_all[va_idx]
        if extra is not None:
            vset, tset = set(vt), set(dt)
            ex = extra[extra["fl"].map(lambda s: args.full or f in s) & ~extra["t"].isin(vset) & ~extra["t"].isin(tset)]
            assert dt_lg is None, "extra rows + KD not supported"
            dt = list(dt) + ex["t"].tolist()
            dy = np.concatenate([dy, ex["label"].map(C2I).to_numpy(np.int64)])
            dw = np.concatenate([dw, ex["weight"].to_numpy(np.float32)])
            print(f"  fold {f}: +{len(ex):,} extra rows (weight mean {ex['weight'].mean() if len(ex) else 0:.2f})", flush=True)

        tr_ids = tok_all(tok, [prefix + t for t in dt], max_len, add_eos=add_eos, query_text=query_text)
        tr_ids_base = tr_ids
        va_ids = tok_all(tok, [prefix + t for t in vt], max_len, add_eos=add_eos, query_text=query_text)

        cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
        if hasattr(cfg, "use_cache"):
            cfg.use_cache = False
        bb = AutoModel.from_pretrained(args.model, config=cfg, trust_remote_code=args.trust_remote_code)
        if device.type == "cuda" and vram_gb < 22 and not args.use_lora:
            try:
                bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception:
                pass

        if args.use_lora:
            from peft import LoraConfig, get_peft_model
            tmods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] if is_decoder else ["query", "key", "value", "dense"]
            bb = get_peft_model(bb, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none", target_modules=tmods))

        model = UniversalClassifier(cfg, out_dim, bb, kind=kind, pooling=pooling).to(device)
        # Soup-friendly: identical starting head across all folds!
        if init_head_p.exists():
            model.head.load_state_dict(torch.load(init_head_p, map_location=device, weights_only=True))
        else:
            torch.save({k: v.detach().cpu() for k, v in model.head.state_dict().items()}, init_head_p)

        n_params_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n--- Fold {f} | dedup_tr={len(dt):,} | val={len(va_idx):,} | trainable={n_params_tr:,} ---", flush=True)

        ga = max(1, args.eff_batch_size // args.batch_size)
        sampler = LengthGroupedBatchSampler([len(x) for x in tr_ids], args.batch_size, seed=args.seed + f)
        nw = 0 if device.type == "mps" else 2
        tr_ds = TokDS(tr_ids, dy, dw, dt_lg, dt_m)
        tr_loader = DataLoader(tr_ds, batch_sampler=sampler, num_workers=nw, pin_memory=(device.type == "cuda"), collate_fn=make_collate(pad_id, not is_sent))

        if args.use_lora:
            pg = [
                {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": lr, "weight_decay": 0.01},
                {"params": list(model.head.parameters()), "lr": head_lr, "weight_decay": 0.01},
            ]
        else:
            pg = get_llrd_groups(model, lr, head_lr, llrd=args.llrd, wd=0.01)

        opt = torch.optim.AdamW(pg, eps=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        spe = math.ceil(len(tr_loader) / ga)
        total_steps = math.ceil(spe * epochs)
        sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.08), total_steps)
        ev_every = max(1, spe // 2)

        best_f1, best_raw, best_param, best_vlg, best_state = -1.0, -1.0, None, None, None
        gs, rloss = 0, 0.0
        opt.zero_grad(set_to_none=True)

        for ep in range(math.ceil(epochs)):
            if args.aug_prob > 0:
                arng = random.Random(args.seed * 1000 + f * 10 + ep)
                sel = [i for i in range(len(dt)) if arng.random() < args.aug_prob]
                new_t = [augment_title(dt[i], arng) for i in sel]
                chg = [(i, t) for i, t in zip(sel, new_t) if t != dt[i]]
                new_ids = list(tr_ids_base)
                if chg:
                    for (i, _), s in zip(chg, tok_all(tok, [prefix + t for _, t in chg], max_len, add_eos=add_eos, query_text=query_text)):
                        new_ids[i] = s
                tr_ds.ids = new_ids  # workers fork per epoch -> they see this list
                print(f"  epoch {ep}: augmented {len(chg):,}/{len(dt):,} titles (selected {len(sel):,})", flush=True)
            model.train()
            for ms, b in enumerate(tr_loader, 1):
                ii = b["input_ids"].to(device); am = b["attention_mask"].to(device)
                yb = b["y"].to(device); wb = b["w"].to(device)
                tlg_b = b["t_lg"].to(device) if "t_lg" in b else None
                tm_b = b["t_m"].to(device) if "t_m" in b else None

                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    lg = model(ii, am)
                    loss = compute_loss(lg, yb, wb, is_sent, ls, tlg_b, tm_b, args.kd_alpha, args.kd_temp)
                    if args.rdrop > 0:
                        lg2 = model(ii, am)
                        loss2 = compute_loss(lg2, yb, wb, is_sent, ls, tlg_b, tm_b, args.kd_alpha, args.kd_temp)
                        if is_sent:
                            kl1 = F.kl_div(F.log_softmax(lg, -1), F.softmax(lg2, -1), reduction="batchmean")
                            kl2 = F.kl_div(F.log_softmax(lg2, -1), F.softmax(lg, -1), reduction="batchmean")
                        else:
                            p1 = torch.sigmoid(lg.squeeze(-1)).clamp(1e-6, 1 - 1e-6)
                            p2 = torch.sigmoid(lg2.squeeze(-1)).clamp(1e-6, 1 - 1e-6)
                            kl1 = (p1 * (p1.log() - p2.log()) + (1 - p1) * ((1 - p1).log() - (1 - p2).log())).mean()
                            kl2 = (p2 * (p2.log() - p1.log()) + (1 - p2) * ((1 - p2).log() - (1 - p1).log())).mean()
                        loss = 0.5 * (loss + loss2) + args.rdrop * 0.5 * (kl1 + kl2)
                    loss = loss / ga

                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                rloss += float(loss.item())

                if ms % ga == 0 or ms == len(tr_loader):
                    if use_scaler:
                        scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if use_scaler:
                        scaler.step(opt); scaler.update()
                    else:
                        opt.step()
                    opt.zero_grad(set_to_none=True); sched.step(); gs += 1
                    if gs % max(1, ev_every // 2) == 0:
                        print(f"  step {gs}/{total_steps} (ep {gs/spe:.2f}) | loss={rloss/max(1,ev_every//2):.4f} | {(time.time()-t0)/60:.1f}m", flush=True)
                        rloss = 0.0
                    if (not args.full) and (gs % ev_every == 0 or gs == total_steps):
                        vlg = predict_dedup(model, va_ids, pad_id, max(64, args.batch_size * 2), device, amp_dtype, use_amp, out_dim)
                        if is_sent:
                            rf = f1_3(vy, np.argmax(vlg, 1)); bp, tf = opt_bias_3(vy, vlg)
                            print(f"  >>> F{f} EVAL {gs}: raw={rf:.5f} | tuned={tf:.5f} | bias={[round(x,3) for x in bp]}", flush=True)
                        else:
                            rf = f1_bin(vy, (vlg >= 0.0).astype(np.int64)); bp, tf = opt_thresh_bin(vy, vlg)
                            print(f"  >>> F{f} EVAL {gs}: raw@0.5={rf:.5f} | tuned={tf:.5f} @ t={bp:.3f}", flush=True)
                        if tf > best_f1:
                            best_f1, best_raw, best_param, best_vlg = tf, rf, bp, vlg
                            if args.use_lora:
                                # Save only LoRA + head tensors in CPU RAM (tiny!)
                                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ("lora_" in k or k.startswith("head."))}
                            else:
                                torch.save({k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}, fdir / "model_fp16.pt")
                            print(f"      *** NEW BEST F{f}: {best_f1:.5f} ***", flush=True)
                        model.train()
                        if device.type == "mps":
                            torch.mps.empty_cache()
                    if gs >= total_steps:
                        break

        if args.full:  # no validation: keep the weights after the last step
            torch.save({k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}, fdir / "model_fp16.pt")
            best_vlg = np.zeros((0, out_dim), np.float32); best_f1 = best_raw = float("nan"); best_param = None
            print(f"  [FULL] trained {gs} steps on {len(dt):,} titles; saved final weights", flush=True)
        # Load best & merge LoRA if used -> pure UniversalClassifier fp16 state_dict!
        if args.use_lora:
            cur_sd = model.state_dict()
            for k, v in best_state.items():
                cur_sd[k].copy_(v.to(device))
            model.backbone = model.backbone.merge_and_unload()
            n_params = int(sum(p.numel() for p in model.parameters()))
            torch.save({k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}, fdir / "model_fp16.pt")
        else:
            sd = torch.load(fdir / "model_fp16.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(sd, strict=True); del sd
            model.float().to(device)
            n_params = int(sum(p.numel() for p in model.parameters()))

        assert n_params <= 1_000_000_000, f"Single model exceeds 1B: {n_params:,}"
        tlg = predict_dedup(model, te_ids, pad_id, max(64, args.batch_size * 2), device, amp_dtype, use_amp, out_dim)
        np.save(fdir / "val_logits.npy", best_vlg.astype(np.float32))
        np.save(fdir / "val_ids.npy", ids_all[va_idx])
        np.save(fdir / "test_logits.npy", tlg.astype(np.float32))
        cfg.save_pretrained(fdir); tok.save_pretrained(fdir)

        meta = {
            "id": args.model, "track": args.track, "license": lic, "kind": kind, "pooling": pooling,
            "prefix": prefix, "query_text": query_text, "add_eos": add_eos, "max_len": max_len, "weights_file": "model_fp16.pt",
            "param_count": n_params, "params": n_params, "classes": CLASSES,
            "best_raw": best_raw, "best_f1": best_f1, "best_param": best_param,
            "fold": f, "seed": args.seed + f, "use_lora": args.use_lora,
            "kd": args.teacher_oof is not None, "time_min": round((time.time() - t0) / 60, 2),
        }
        (fdir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        oof[va_idx] = best_vlg.astype(np.float32); oof_mask[va_idx] = True; te_sum += tlg; done_dirs.append(fdir)
        print(f"[DONE] Fold {f} | params={n_params:,} | F1={best_f1:.5f} | {meta['time_min']}m", flush=True)

        del model, bb, opt, scaler, sched, tr_loader, best_state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.full:
        print(f"[FULL DONE] test logits -> {args.out_dir / 'full' / 'test_logits.npy'}", flush=True)
        return
    # Save full OOF & 5-fold averaged test logits
    if done_dirs:
        np.save(args.out_dir / "oof_logits.npy", oof)
        np.save(args.out_dir / "oof_mask.npy", oof_mask)
        te_avg = (te_sum / len(done_dirs)).astype(np.float32)
        np.save(args.out_dir / "test_logits_foldavg.npy", te_avg)

        yv, lv = y_all[oof_mask], oof[oof_mask]
        rf = f1_3(yv, np.argmax(lv, 1)) if is_sent else f1_bin(yv, (lv >= 0.0).astype(np.int64))
        bp, tf = opt_bias_3(yv, lv) if is_sent else opt_thresh_bin(yv, lv)
        print(f"\n=== ALL DONE ({len(done_dirs)} folds) | OOF raw={rf:.5f} | tuned={tf:.5f} | param={bp} ===")

        preds = [CLASSES[i] for i in np.argmax(te_avg + np.asarray(bp), 1)] if is_sent else (1 / (1 + np.exp(-np.clip(te_avg, -40, 40))) >= float(bp)).astype(np.int32)
        sub_p = args.out_dir / f"submission_{args.track}_{args.out_dir.name}.csv"
        pd.DataFrame({"id": df_te["id"], "label": preds}).to_csv(sub_p, index=False)
        print(f"  Saved fold-avg submission -> {sub_p}")

        if len(done_dirs) >= 2:
            soup_dir = args.out_dir / "soup"
            build_soup(done_dirs, soup_dir)
            # Also evaluate soup test logits on GPU right now so we can compare against fold-avg!
            scfg = AutoConfig.from_pretrained(soup_dir, trust_remote_code=args.trust_remote_code)
            if hasattr(scfg, "use_cache"):
                scfg.use_cache = False
            sbb = AutoModel.from_config(scfg, trust_remote_code=args.trust_remote_code)
            smodel = UniversalClassifier(scfg, out_dim, sbb, kind=kind, pooling=pooling)
            smodel.load_state_dict(torch.load(soup_dir / "model_fp16.pt", map_location="cpu", weights_only=True), strict=True)
            smodel.float().to(device).eval()
            tlg_soup = predict_dedup(smodel, te_ids, pad_id, max(64, args.batch_size * 2), device, amp_dtype, use_amp, out_dim)
            np.save(soup_dir / "test_logits.npy", tlg_soup.astype(np.float32))
            p_avg = np.argmax(te_avg + np.asarray(bp), 1) if is_sent else (te_avg >= 0).astype(int)
            p_soup = np.argmax(tlg_soup + np.asarray(bp), 1) if is_sent else (tlg_soup >= 0).astype(int)
            agree = float((p_avg == p_soup).mean()) * 100.0
            print(f"  [SOUP CHECK] Agreement with {len(done_dirs)}-fold logit avg on test: {agree:.2f}%")
            spreds = [CLASSES[i] for i in p_soup] if is_sent else (1 / (1 + np.exp(-np.clip(tlg_soup, -40, 40))) >= float(bp)).astype(np.int32)
            pd.DataFrame({"id": df_te["id"], "label": spreds}).to_csv(args.out_dir / f"submission_{args.track}_{args.out_dir.name}_SOUP.csv", index=False)


if __name__ == "__main__":
    main()
