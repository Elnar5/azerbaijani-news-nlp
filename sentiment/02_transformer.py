"""Sentiment: fine-tune a multilingual encoder (3 classes). Train on GPU (Colab), inference works on CPU.
Compatible with transformers 4.4x and 5.x (no warmup_ratio; warmup steps computed manually).
Works with XLM-R / mDeBERTa / ModernBERT (e.g. jhu-clsp/mmBERT-base): tokenizer outputs the model does not accept
(token_type_ids) are dropped. Loss: --focal_gamma 2.0 = focal loss, --label_smoothing 0.1 (both default 0 = plain CE).

Usage:
  python 02_transformer.py --model xlm-roberta-large --tag xlmrl --epochs 3 --lr 1e-5 --bs 32
  python 02_transformer.py --model xlm-roberta-large --tag xlmrl --epochs 3 --lr 1e-5 --full
  python 02_transformer.py --predict_only --ckpt ckpt/xlmrl_full --tag xlmrl_full --device cpu
  python 02_transformer.py --model jhu-clsp/mmBERT-base --tag mmbert --lr 3e-5 --focal_gamma 2.0
Outputs oof/val_<tag>.csv and oof/test_<tag>.csv with columns id,(sentiment),p_Neqativ,p_Neytral,p_Pozitiv.
"""
import os, math, argparse, time
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from sklearn.metrics import f1_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments,
                          Trainer, DataCollatorWithPadding)
from common import load, time_split, full_train, seed_everything, OOF, SEED, LABELS, L2I, TARGET
from train_utils import LossTrainer, model_inputs

p = argparse.ArgumentParser()
p.add_argument("--model", default="xlm-roberta-base")
p.add_argument("--tag", default="xlmrb")
p.add_argument("--epochs", type=float, default=3)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--max_len", type=int, default=64)
p.add_argument("--seed", type=int, default=SEED)
p.add_argument("--full", action="store_true")
p.add_argument("--predict_only", action="store_true")
p.add_argument("--ckpt", default=None)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--focal_gamma", type=float, default=0.0, help="0 = cross-entropy, 2.0 = focal loss")
p.add_argument("--label_smoothing", type=float, default=0.0)
p.add_argument("--limit", type=int, default=0, help="SMOKE TEST ONLY: use N train / N val / N test rows")
p.add_argument("--bf16", action="store_true", help="bf16 mixed precision instead of fp16 (H100/A100)")
p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4,
               help="DataLoader workers (default 4; 0 on Windows, where spawn re-runs this unguarded script)")
args = p.parse_args()
seed_everything(args.seed); os.makedirs(OOF, exist_ok=True)


class DS(Dataset):
    def __init__(self, texts, tok, labels=None):
        enc = tok(list(texts), truncation=True, max_length=args.max_len)
        self.enc = model_inputs(model, enc)          # e.g. no token_type_ids for ModernBERT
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
        out.append(torch.softmax(model(**model_inputs(model, enc)).logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def save(ids, P, path, y=None):
    d = pd.DataFrame(P, columns=[f"p_{l}" for l in LABELS]); d.insert(0, "id", np.asarray(ids))
    if y is not None: d.insert(1, TARGET, np.asarray(y))
    d.to_csv(path, index=False)


tr, te = load()
if args.limit: te = te.head(args.limit)
if args.predict_only:
    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(args.ckpt)
    if args.device == "cpu": torch.set_num_threads(os.cpu_count())
    t0 = time.time(); save(te.id, predict(model, tok, te.title.values, bs=64), f"{OOF}/test_{args.tag}.csv")
    print(f"test predicted in {time.time()-t0:.0f}s on {args.device}"); raise SystemExit

trn, val = (full_train(tr), None) if args.full else time_split(tr)
if args.limit:
    trn = trn.sample(min(args.limit, len(trn)), random_state=args.seed).reset_index(drop=True)
    if val is not None: val = val.head(args.limit).reset_index(drop=True)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(
    args.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I)
print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.0f}M | train {len(trn)} | "
      f"loss: {'focal g=' + str(args.focal_gamma) if args.focal_gamma else 'CE'} ls={args.label_smoothing}")

steps = math.ceil(len(trn) / args.bs) * args.epochs
warmup = int(0.06 * steps)

def metrics(ev):
    return {"f1_macro": f1_score(ev.label_ids, ev.predictions.argmax(-1), average="macro")}

out_dir = f"ckpt/{args.tag}" + ("_full" if args.full else "")
targs = TrainingArguments(
    output_dir=out_dir, num_train_epochs=args.epochs, learning_rate=args.lr,
    per_device_train_batch_size=args.bs, per_device_eval_batch_size=256,
    warmup_steps=warmup, weight_decay=0.01, lr_scheduler_type="linear",
    fp16=torch.cuda.is_available() and not args.bf16, bf16=args.bf16,
    seed=args.seed, data_seed=args.seed,
    eval_strategy="no" if args.full else "epoch", save_strategy="no",
    logging_steps=100, report_to="none",
    dataloader_num_workers=args.workers,
)
trainer = LossTrainer(model=model, args=targs, focal_gamma=args.focal_gamma, label_smoothing=args.label_smoothing,
                  train_dataset=DS(trn.title.values, tok, trn[TARGET].map(L2I).values),
                  eval_dataset=None if val is None else DS(val.title.values, tok, val[TARGET].map(L2I).values),
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=None if val is None else metrics)
trainer.train()
trainer.save_model(out_dir); tok.save_pretrained(out_dir)

if val is not None:
    pv = predict(trainer.model, tok, val.title.values)
    print(f"VAL macro-F1 (argmax) = {f1_score(val[TARGET].map(L2I), pv.argmax(1), average='macro'):.4f}")
    save(val.id, pv, f"{OOF}/val_{args.tag}.csv", val[TARGET])
save(te.id, predict(trainer.model, tok, te.title.values), f"{OOF}/test_{args.tag}{'_full' if args.full else ''}.csv")
print("saved", out_dir)
