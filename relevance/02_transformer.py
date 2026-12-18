"""Fine-tune a multilingual encoder for binary relevance (train on GPU: Colab/Kaggle/any cloud; inference runs on CPU).

Usage:
  python 02_transformer.py --model xlm-roberta-large --tag xlmrl --epochs 2 --lr 1e-5 --bs 32
  python 02_transformer.py --model xlm-roberta-large --tag xlmrl --full      # final refit on all train
  python 02_transformer.py --predict_only --ckpt ckpt/xlmrl_full --tag xlmrl_full --device cpu
Outputs oof/val_<tag>.csv and oof/test_<tag>.csv (probabilities).
"""
import os, argparse, time, math
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from sklearn.metrics import f1_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments,
                          Trainer, DataCollatorWithPadding, TrainerCallback)
from common import load, time_split, full_train, seed_everything, OOF, SEED


class SkipNonFinite(TrainerCallback):
    """bf16 has no loss scaler, so a single batch with NaN/inf gradients turns every weight into NaN for the rest of
    training (seen with e5-large / bge-m3 on relevance). Like fp16's GradScaler, drop that step's gradients before
    optimizer.step() (runs after grad clipping); if it keeps happening (> --max_skips), stop: the script then exits
    with an error and writes no checkpoint or oof."""
    skipped, diverged = 0, False

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if grads and not torch.isfinite(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))):
            for p in model.parameters():
                p.grad = None                      # AdamW skips parameters without a gradient
            SkipNonFinite.skipped += 1
            print(f"[nan-guard] non-finite gradients at step {state.global_step + 1}: optimizer step skipped "
                  f"({SkipNonFinite.skipped} so far)", flush=True)
            if SkipNonFinite.skipped > MAX_SKIPS:
                print(f"[nan-guard] more than {MAX_SKIPS} skipped steps: training diverged, stopping", flush=True)
                SkipNonFinite.diverged = True; control.should_training_stop = True
        return control


class GuardedTrainer(Trainer):
    """Trainer that prints the titles of a batch whose loss is NaN/inf (diagnostics for SkipNonFinite)."""
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
        if not torch.isfinite(loss.detach()).item():
            bad = ~torch.isfinite(outputs.logits.detach().float()).all(-1)
            rows = inputs["input_ids"][bad] if bad.any() else inputs["input_ids"]
            print(f"[nan-guard] non-finite loss at step {self.state.global_step + 1}: non-finite logits in "
                  f"{int(bad.sum())}/{len(bad)} rows; titles: {tok.batch_decode(rows[:5], skip_special_tokens=True)}",
                  flush=True)
        return (loss, outputs) if return_outputs else loss


p = argparse.ArgumentParser()
p.add_argument("--model", default="xlm-roberta-base")
p.add_argument("--tag", default="xlmrb")
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--max_len", type=int, default=64)   # headlines: p99 < 64 tokens
p.add_argument("--warmup", type=float, default=0.06, help="warmup as a fraction of total optimizer steps")
p.add_argument("--limit", type=int, default=0, help="debug only: keep first N rows of train/val/test")
p.add_argument("--bf16", action="store_true", help="bf16 mixed precision instead of fp16 (H100/A100)")
p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4,
               help="DataLoader workers (default 4; 0 on Windows, where spawn re-runs this unguarded script)")
p.add_argument("--max_skips", type=int, default=20, help="abort after this many optimizer steps with NaN/inf gradients")
p.add_argument("--seed", type=int, default=SEED)
p.add_argument("--full", action="store_true", help="train on all deduped train (no val)")
p.add_argument("--predict_only", action="store_true")
p.add_argument("--ckpt", default=None)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()
MAX_SKIPS = args.max_skips
seed_everything(args.seed); os.makedirs(OOF, exist_ok=True)


class DS(Dataset):
    def __init__(self, texts, tok, labels=None):
        self.enc = tok(list(texts), truncation=True, max_length=args.max_len)
        self.labels = labels
    def __len__(self): return len(self.enc["input_ids"])
    def __getitem__(self, i):
        d = {k: v[i] for k, v in self.enc.items()}
        if self.labels is not None: d["labels"] = int(self.labels[i])
        return d


@torch.no_grad()
def predict(model, tok, texts, bs=256):
    model.eval().to(args.device); out = []
    for i in range(0, len(texts), bs):
        enc = tok(list(texts[i:i + bs]), truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to(args.device)
        out.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


tr, te = load()
if args.predict_only:
    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(args.ckpt)
    if args.device == "cpu": torch.set_num_threads(os.cpu_count())
    t0 = time.time(); pt = predict(model, tok, te.title.values, bs=64)
    pd.DataFrame({"id": te.id, "p": pt}).to_csv(f"{OOF}/test_{args.tag}.csv", index=False)
    print(f"test predicted in {time.time()-t0:.0f}s on {args.device}"); raise SystemExit

if args.full:
    trn, val = full_train(tr), None
else:
    trn, val = time_split(tr)
if args.limit:
    print(f"DEBUG --limit {args.limit}: outputs are NOT valid for blending/submission")
    trn = trn.head(args.limit).reset_index(drop=True)
    val = None if val is None else val.head(args.limit).reset_index(drop=True)
    te = te.head(args.limit).reset_index(drop=True)

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
n_params = sum(p.numel() for p in model.parameters()); print(f"params: {n_params/1e6:.0f}M")

def metrics(ev):
    probs = torch.softmax(torch.tensor(ev.predictions), -1)[:, 1].numpy()
    return {"f1_macro": max(f1_score(ev.label_ids, probs > t, average="macro") for t in np.arange(0.2, 0.71, 0.02))}

out_dir = f"ckpt/{args.tag}" + ("_full" if args.full else "")
# transformers 5.x removed `warmup_ratio`: compute warmup as an exact step count (works on 4.x too).
# Same formula as Trainer: steps/epoch = ceil(N / (bs * n_gpu)), total = ceil(epochs * steps/epoch).
n_dev = max(1, torch.cuda.device_count()) if args.device == "cuda" else 1
total_steps = math.ceil(args.epochs * math.ceil(len(trn) / (args.bs * n_dev)))
warmup_steps = math.ceil(args.warmup * total_steps)
print(f"train rows: {len(trn)}  total steps: {total_steps}  warmup steps: {warmup_steps}")
targs = TrainingArguments(
    output_dir=out_dir, num_train_epochs=args.epochs, learning_rate=args.lr,
    per_device_train_batch_size=args.bs, per_device_eval_batch_size=256,
    warmup_steps=warmup_steps, weight_decay=0.01, lr_scheduler_type="linear",
    fp16=torch.cuda.is_available() and not args.bf16, bf16=args.bf16,
    seed=args.seed, data_seed=args.seed,
    eval_strategy="no" if args.full else "epoch", save_strategy="no",
    logging_steps=200, report_to="none",
    dataloader_num_workers=args.workers,

)
trainer = GuardedTrainer(model=model, args=targs, train_dataset=DS(trn.title.values, tok, trn.relevant.values),
                  eval_dataset=None if val is None else DS(val.title.values, tok, val.relevant.values),
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=None if val is None else metrics,
                  callbacks=[SkipNonFinite()])
trainer.train()
print(f"[nan-guard] optimizer steps skipped for NaN/inf gradients: {SkipNonFinite.skipped}")
if SkipNonFinite.diverged:
    raise SystemExit(f"training diverged ({SkipNonFinite.skipped} steps with NaN/inf gradients): "
                     "no checkpoint or oof written")
trainer.save_model(out_dir); tok.save_pretrained(out_dir)

if val is not None:
    pv = predict(trainer.model, tok, val.title.values)
    assert np.isfinite(pv).all(), "non-finite val probabilities: not saving oof"
    best = max((f1_score(val.relevant, pv > t, average="macro"), t) for t in np.arange(0.2, 0.71, 0.01))
    print(f"VAL macro-F1 best={best[0]:.4f} @th={best[1]:.2f}")
    pd.DataFrame({"id": val.id, "relevant": val.relevant, "p": pv}).to_csv(f"{OOF}/val_{args.tag}.csv", index=False)
pt = predict(trainer.model, tok, te.title.values)
assert np.isfinite(pt).all(), "non-finite test probabilities: not saving oof"
pd.DataFrame({"id": te.id, "p": pt}).to_csv(f"{OOF}/test_{args.tag}{'_full' if args.full else ''}.csv", index=False)
print("saved", out_dir)
