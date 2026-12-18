"""
Cloud GPU Knowledge Distillation Teacher (OOF ONLY!)
Generates out-of-fold soft logits on train.csv using a large Apache-2.0/MIT model
(e.g., Qwen/Qwen3-Embedding-4B or Qwen/Qwen3-Embedding-8B or Qwen/Qwen3-4B-Base).

100% CONSTRAINT-COMPLIANT:
  - NEVER opens, reads, or touches test.csv!
  - NEVER loaded at inference (does NOT count toward the 1B inference parameter limit, Section 8.1).
  - Strictly uses the shared near-duplicate StratifiedGroupKFold split (*_neardup_folds.csv).
  - Supports automatic 4-bit QLoRA on 15-24 GB GPUs (T4/L4/3090/4090) and native bf16 LoRA on A100/H100.
  - Resumable per fold: skips any fold_k that already has val_logits.npy.
  - Outputs:
      <out_dir>/fold_{k}/val_logits.npy, val_ids.npy, metrics.json
      <out_dir>/teacher_oof.npy       (float32, aligned 1-to-1 to train.csv!)
      <out_dir>/teacher_oof_mask.npy  (bool, True where OOF was computed)
      <out_dir>/teacher_summary.json

Usage:
  # Sentiment (A100 40/80GB):
  python work/cloud_train_teacher.py --track sentiment --model Qwen/Qwen3-Embedding-8B --folds 0 1 2 3 4 --out-dir outputs/teacher_sent_qwen3_8b

  # Sentiment (L4/T4/4090 15-24GB with 4-bit QLoRA):
  python work/cloud_train_teacher.py --track sentiment --model Qwen/Qwen3-Embedding-4B --qlora --folds 0 1 2 3 4 --out-dir outputs/teacher_sent_qwen3_4b
"""
import argparse
import gc
import json
import math
import os
import random
import re
import time
import unicodedata
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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


def opt_bias_3(yt: np.ndarray, lg: np.ndarray):
    bb, bf = (0.0, 0.0), -1.0
    for b1 in np.linspace(-1.2, 1.2, 25):
        for b2 in np.linspace(-1.2, 1.2, 25):
            s = f1_3(yt, np.argmax(lg + np.array([0.0, b1, b2]), 1))
            if s > bf:
                bf, bb = s, (float(b1), float(b2))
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


def dedup_rows(texts: list[str], y: np.ndarray):
    d = pd.DataFrame({"t": texts, "y": y})
    cnt = d.groupby(["t", "y"], sort=False).size().reset_index(name="c")
    mx = cnt.groupby("t")["c"].transform("max")
    top = cnt[cnt["c"] == mx]
    tc = top.groupby("t").size()
    top = top[top["t"].isin(set(tc[tc == 1].index))].copy()
    tot = d.groupby("t", sort=False).size()
    w = np.log1p(top["t"].map(tot).to_numpy(np.float32))
    return top["t"].tolist(), top["y"].to_numpy(np.int64), w / w.mean()


class TokDS(Dataset):
    def __init__(self, ids, y=None, w=None):
        self.ids, self.y, self.w = ids, y, w

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        d = {"ids": self.ids[i]}
        if self.y is not None:
            d["y"] = self.y[i]
        if self.w is not None:
            d["w"] = float(self.w[i])
        return d


class LengthGroupedBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, seed=42, mega_mult=32):
        self.lengths = lengths
        self.bs = batch_size
        self.seed = seed
        self.mega = batch_size * mega_mult
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        idxs = list(range(len(self.lengths)))
        rng.shuffle(idxs)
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
        return out
    return fn


def tok_all(tok, texts, ml, add_eos=True):
    out = []
    eos_id = tok.eos_token_id
    eff_ml = ml - 1 if (add_eos and eos_id is not None) else ml
    for i in range(0, len(texts), 16384):
        batch = tok(texts[i:i + 16384], truncation=True, max_length=eff_ml, padding=False)["input_ids"]
        if add_eos and eos_id is not None:
            batch = [(s if (len(s) > 0 and s[-1] == eos_id) else s + [eos_id]) for s in batch]
        out.extend(batch)
    return out


class TeacherClassifier(nn.Module):
    def __init__(self, backbone, hidden_size: int, out_dim: int, kind: str = "decoder", pooling: str = "eos_mean", dropout: float = 0.2):
        super().__init__()
        self.backbone = backbone
        self.kind = kind
        self.pooling = pooling
        in_dim = hidden_size * 2 if pooling in ("eos_mean", "cls_mean") else hidden_size
        self.dropouts = nn.ModuleList([nn.Dropout(max(0.0, min(0.5, dropout + 0.05 * i))) for i in range(-1, 4)])
        self.head = nn.Linear(in_dim, out_dim)

    def forward(self, input_ids, attention_mask):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
        if self.pooling == "eos":
            last_idx = attention_mask.sum(1).clamp(min=1) - 1
            feat = h[torch.arange(h.size(0), device=h.device), last_idx]
        elif self.pooling == "eos_mean":
            m = attention_mask.unsqueeze(-1).type_as(h)
            mean_f = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
            last_idx = attention_mask.sum(1).clamp(min=1) - 1
            eos_f = h[torch.arange(h.size(0), device=h.device), last_idx]
            feat = torch.cat([eos_f, mean_f], dim=-1)
        elif self.pooling == "cls":
            feat = h[:, 0]
        else:
            m = attention_mask.unsqueeze(-1).type_as(h)
            mean_f = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
            feat = torch.cat([h[:, 0], mean_f], dim=-1)
        if self.training:
            return sum(self.head(dp(feat)) for dp in self.dropouts) / len(self.dropouts)
        return self.head(feat)


@torch.no_grad()
def predict_dedup(model, ids_list, pad_id, bs, device, amp_dtype, use_amp, out_dim):
    model.eval()
    n = len(ids_list)
    uniq, seen, inv = [], {}, [0] * n
    for i, s in enumerate(ids_list):
        k = tuple(s)
        idx = seen.get(k)
        if idx is None:
            idx = len(uniq); seen[k] = idx; uniq.append(s)
        inv[i] = idx
    nu = len(uniq)
    order = sorted(range(nu), key=lambda i: len(uniq[i]), reverse=True)
    loader = DataLoader(TokDS([uniq[i] for i in order]), batch_size=bs, shuffle=False, num_workers=2, collate_fn=make_collate(pad_id, out_dim == 1))
    ures = np.zeros((nu, out_dim), np.float32)
    pos = 0
    for b in loader:
        k = b["input_ids"].size(0)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            lg = model(b["input_ids"].to(device), b["attention_mask"].to(device)).float().cpu().numpy()
        for j in range(k):
            ures[order[pos + j]] = lg[j]
        pos += k
    res = ures[np.asarray(inv, dtype=np.int64)]
    return res[:, 0] if out_dim == 1 else res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["sentiment", "relevance"], required=True)
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-Embedding-4B")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--splits-dir", type=Path, default=Path("work/splits"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eff-batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--head-lr", type=float, default=5e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=72)
    ap.add_argument("--pooling", choices=["eos_mean", "eos", "cls_mean", "cls"], default="eos_mean")
    ap.add_argument("--qlora", action="store_true", help="Force 4-bit NF4 QLoRA (auto-enabled if VRAM < 30GB for >=4B)")
    ap.add_argument("--no-prefix", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    assert torch.cuda.is_available(), "CUDA GPU required for teacher training!"
    device = torch.device("cuda")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    native_bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    use_qlora = args.qlora or (vram_gb < 30.0 and ("4B" in args.model or "7B" in args.model or "8B" in args.model))
    is_decoder = any(k in args.model.lower() for k in ("qwen", "llama", "mistral", "gemma"))
    prefix = "" if (args.no_prefix or not is_decoder or "embedding" not in args.model.lower()) else QWEN_INSTRUCT[args.track]

    print(f"=== TEACHER [{args.track}] | model={args.model} | GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f}GB) | bf16={native_bf16} | qlora={use_qlora} ===")
    print("  [CHECK] test.csv is NEVER read by this script. OOF-only teacher for KD!")

    is_sent = args.track == "sentiment"
    out_dim = 3 if is_sent else 1
    df_tr = pd.read_csv(args.data_dir / f"{args.track}_train.csv")
    sp = pd.read_csv(args.splits_dir / f"{args.track}_neardup_folds.csv")[["id", "fold"]]
    folds_arr = df_tr[["id"]].merge(sp, on="id", how="left")["fold"].to_numpy(np.int64)
    texts_all = [clean_text(t) for t in df_tr["title"].tolist()]
    y_all = (df_tr["sentiment"].map(C2I) if is_sent else df_tr["relevant"]).to_numpy(np.int64)
    ids_all = df_tr["id"].to_numpy(np.int64)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    oof_p = args.out_dir / "teacher_oof.npy"
    mask_p = args.out_dir / "teacher_oof_mask.npy"
    oof = np.load(oof_p) if oof_p.exists() else np.zeros((len(df_tr), 3) if is_sent else (len(df_tr),), np.float32)
    mask = np.load(mask_p) if mask_p.exists() else np.zeros(len(df_tr), dtype=bool)
    id_to_row = {int(i): r for r, i in enumerate(ids_all)}

    for f in args.folds:
        fdir = args.out_dir / f"fold_{f}"
        if (fdir / "val_logits.npy").exists() and (fdir / "metrics.json").exists():
            m = json.loads((fdir / "metrics.json").read_text())
            vl = np.load(fdir / "val_logits.npy")
            vids = np.load(fdir / "val_ids.npy")
            rows = np.array([id_to_row[int(i)] for i in vids], dtype=np.int64)
            oof[rows] = vl
            mask[rows] = True
            print(f"[SKIP] Fold {f} already done -> raw={m['best_raw']:.5f} tuned={m['best_f1']:.5f}")
            continue

        t0 = time.time()
        set_seed(args.seed + f)
        fdir.mkdir(parents=True, exist_ok=True)
        va_idx = np.where(folds_arr == f)[0]
        tr_idx = np.where(folds_arr != f)[0]
        dt, dy, dw = dedup_rows([texts_all[i] for i in tr_idx], y_all[tr_idx])
        vt = [texts_all[i] for i in va_idx]
        vy = y_all[va_idx]

        tr_ids = tok_all(tok, [prefix + t for t in dt], args.max_len, add_eos=is_decoder)
        va_ids = tok_all(tok, [prefix + t for t in vt], args.max_len, add_eos=is_decoder)

        cfg = AutoConfig.from_pretrained(args.model)
        if hasattr(cfg, "use_cache"):
            cfg.use_cache = False

        load_kw = {"config": cfg}
        if use_qlora:
            from transformers import BitsAndBytesConfig
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=amp_dtype,
            )
            load_kw["device_map"] = {"": 0}
        else:
            load_kw["torch_dtype"] = amp_dtype

        bb = AutoModel.from_pretrained(args.model, **load_kw)
        if use_qlora:
            bb = prepare_model_for_kbit_training(bb, use_gradient_checkpointing=True)
        else:
            bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        target_mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] if is_decoder else ["query", "key", "value", "dense"]
        lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none", target_modules=target_mods)
        bb = get_peft_model(bb, lcfg)
        if not use_qlora:
            bb = bb.to(device)

        hdim = getattr(cfg, "hidden_size", getattr(cfg, "d_model", 1024))
        model = TeacherClassifier(bb, hdim, out_dim, kind=("decoder" if is_decoder else "encoder"), pooling=args.pooling)
        model.head = model.head.float().to(device)

        tr_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n--- Fold {f} | dedup_tr={len(dt):,} | val={len(va_idx):,} | trainable={tr_params:,} ---", flush=True)

        ga = max(1, args.eff_batch_size // args.batch_size)
        sampler = LengthGroupedBatchSampler([len(x) for x in tr_ids], args.batch_size, seed=args.seed + f)
        tr_loader = DataLoader(TokDS(tr_ids, dy, dw), batch_sampler=sampler, num_workers=2, pin_memory=True, collate_fn=make_collate(pad_id, not is_sent))

        opt = torch.optim.AdamW([
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": args.lr, "weight_decay": 0.01},
            {"params": list(model.head.parameters()), "lr": args.head_lr, "weight_decay": 0.01},
        ], eps=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=(not native_bf16))
        spe = math.ceil(len(tr_loader) / ga)
        total_steps = math.ceil(spe * args.epochs)
        sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.08), total_steps)
        ev_every = max(1, spe // 2)

        best_f1, best_raw, best_param, best_vlg = -1.0, -1.0, None, None
        gs, rloss = 0, 0.0
        opt.zero_grad(set_to_none=True)

        for ep in range(math.ceil(args.epochs)):
            model.train()
            for ms, b in enumerate(tr_loader, 1):
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                    lg = model(b["input_ids"].to(device), b["attention_mask"].to(device))
                    if is_sent:
                        loss_vec = nn.functional.cross_entropy(lg, b["y"].to(device), label_smoothing=0.04, reduction="none")
                    else:
                        yt_s = b["y"].to(device) * 0.96 + 0.02  # mild label smoothing for ~1.5% relevance noise
                        loss_vec = nn.functional.binary_cross_entropy_with_logits(lg.squeeze(-1), yt_s, reduction="none")
                    loss = (loss_vec * b["w"].to(device)).mean() / ga
                scaler.scale(loss).backward()
                rloss += float(loss.item())
                if ms % ga == 0 or ms == len(tr_loader):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); gs += 1
                    if gs % max(1, ev_every // 2) == 0:
                        print(f"  step {gs}/{total_steps} (ep {gs/spe:.2f}) | loss={rloss/max(1,ev_every//2):.4f} | {(time.time()-t0)/60:.1f}m", flush=True)
                        rloss = 0.0
                    if gs % ev_every == 0 or gs == total_steps:
                        vlg = predict_dedup(model, va_ids, pad_id, max(32, args.batch_size * 2), device, amp_dtype, True, out_dim)
                        if is_sent:
                            rf = f1_3(vy, np.argmax(vlg, 1)); bp, tf = opt_bias_3(vy, vlg)
                            print(f"  >>> F{f} EVAL {gs}: raw={rf:.5f} | tuned={tf:.5f} | bias={[round(x,3) for x in bp]}", flush=True)
                        else:
                            rf = f1_bin(vy, (vlg >= 0.0).astype(np.int64)); bp, tf = opt_thresh_bin(vy, vlg)
                            print(f"  >>> F{f} EVAL {gs}: raw@0.5={rf:.5f} | tuned={tf:.5f} @ t={bp:.3f}", flush=True)
                        if tf > best_f1:
                            best_f1, best_raw, best_param, best_vlg = tf, rf, bp, vlg
                            print(f"      *** NEW BEST F{f}: {best_f1:.5f} ***", flush=True)
                        model.train()
                    if gs >= total_steps:
                        break

        np.save(fdir / "val_logits.npy", best_vlg.astype(np.float32))
        np.save(fdir / "val_ids.npy", ids_all[va_idx])
        meta = {"fold": f, "model": args.model, "best_raw": best_raw, "best_f1": best_f1, "best_param": best_param, "time_min": round((time.time() - t0) / 60, 2)}
        (fdir / "metrics.json").write_text(json.dumps(meta, indent=2))

        oof[va_idx] = best_vlg.astype(np.float32)
        mask[va_idx] = True
        np.save(oof_p, oof)
        np.save(mask_p, mask)
        print(f"[SAVED] Fold {f} OOF ({mask.sum():,}/{len(df_tr):,} covered) | {meta['time_min']}m", flush=True)

        del model, bb, opt, scaler, sched, tr_loader
        gc.collect(); torch.cuda.empty_cache()

    if mask.any():
        yv, lv = y_all[mask], oof[mask]
        rf = f1_3(yv, np.argmax(lv, 1)) if is_sent else f1_bin(yv, (lv >= 0.0).astype(np.int64))
        bp, tf = opt_bias_3(yv, lv) if is_sent else opt_thresh_bin(yv, lv)
        summary = {"model": args.model, "track": args.track, "covered": int(mask.sum()), "total": len(df_tr), "oof_raw": rf, "oof_tuned": tf, "param": bp}
        (args.out_dir / "teacher_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"\n=== TEACHER OOF SUMMARY ({mask.sum():,}/{len(df_tr):,}) | raw={rf:.5f} | tuned={tf:.5f} ===")
        print(f"  Use in student KD: --teacher-oof {oof_p} --teacher-mask {mask_p}")


if __name__ == "__main__":
    main()
