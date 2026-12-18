"""Domain-adaptive pretraining (masked LM) of xlm-roberta-large on the news headlines.
GPU (Colab). The result is a plain HF checkpoint that 02_transformer.py can fine-tune:
  python 04_mlm_dapt.py                                   # -> ckpt/xlmrl_dapt/
  python 02_transformer.py --model ckpt/xlmrl_dapt --tag xlmrl_dapt --epochs 3 --lr 1e-5 --bs 32

DATA: every headline of ../relevance/data/train.csv (relevant 0 AND 1; labels are NOT used), deduplicated (~221k).
!!! CONSTRAINT: test.csv is NOT used here in any way. MLM / pretraining on test headlines is forbidden by the
!!! project constraints (no fitting of anything on test data), so this script never opens any test file.

--exclude_val drops relevance rows with id > the sentiment time_split cut (~34k titles, the period of our
validation). Without it every sentiment val title is seen during MLM while test titles never are, which makes
val / novel F1 of a DAPT model optimistic. Use --exclude_val to compare DAPT vs. no-DAPT honestly.
Compatible with transformers 5.x: warmup_steps is computed as an int (no warmup_ratio).
"""
# EXPERIMENT (not used in the final submissions). Run from sentiment/: python experiments/04_mlm_dapt.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # sentiment/ (common.py)
import os, math, argparse, time
import pandas as pd, torch
from torch.utils.data import Dataset
from transformers import (AutoTokenizer, AutoModelForMaskedLM, DataCollatorForLanguageModeling,
                          TrainingArguments, Trainer)
from common import seed_everything, SEED, VAL_QUANTILE, DATA

p = argparse.ArgumentParser()
p.add_argument("--model", default="xlm-roberta-large")
p.add_argument("--out", default="ckpt/xlmrl_dapt")
p.add_argument("--relevance_train", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "..", "..", "relevance", "data", "train.csv"))
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--max_len", type=int, default=64)
p.add_argument("--mlm_prob", type=float, default=0.15)
p.add_argument("--warmup", type=float, default=0.06)
p.add_argument("--seed", type=int, default=SEED)
p.add_argument("--exclude_val", action="store_true", help="drop titles from the sentiment validation period")
p.add_argument("--limit", type=int, default=0, help="use only N titles (smoke test)")
p.add_argument("--save_steps", type=int, default=2000, help="intermediate checkpoints for resuming (0 = off)")
p.add_argument("--resume", action="store_true", help="resume from the last checkpoint in <out>_tmp")
args = p.parse_args()
seed_everything(args.seed)

# ---- corpus: relevance train titles only (NO test.csv) ----
corpus = pd.read_csv(args.relevance_train, usecols=["id", "title"])
corpus = corpus.dropna(subset=["title"])
corpus["title"] = corpus.title.astype(str).str.strip()
if args.exclude_val:
    cut = pd.read_csv(os.path.join(DATA, "train.csv"), usecols=["id"]).id.quantile(VAL_QUANTILE)  # same cut as time_split
    n0 = len(corpus); corpus = corpus[corpus.id <= cut]
    print(f"--exclude_val: dropped {n0 - len(corpus)} rows with id > {cut:.0f}")
texts = corpus.drop_duplicates("title").title.tolist()
if args.limit: texts = texts[:args.limit]
print(f"MLM corpus: {len(texts)} unique titles")

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForMaskedLM.from_pretrained(args.model)
print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.0f}M")


class DS(Dataset):
    def __init__(self, texts):
        self.enc = tok(texts, truncation=True, max_length=args.max_len, return_special_tokens_mask=True)
    def __len__(self): return len(self.enc["input_ids"])
    def __getitem__(self, i): return {k: v[i] for k, v in self.enc.items()}


ds = DS(texts)
steps = math.ceil(len(ds) / args.bs) * args.epochs
warmup = int(args.warmup * steps)                      # int, transformers 5.x has no warmup_ratio
print(f"steps ~{steps:.0f} | warmup {warmup}")

tmp_dir = args.out + "_tmp"
targs = TrainingArguments(
    output_dir=tmp_dir, num_train_epochs=args.epochs, learning_rate=args.lr,
    per_device_train_batch_size=args.bs, warmup_steps=warmup, weight_decay=0.01, lr_scheduler_type="linear",
    fp16=torch.cuda.is_available(), seed=args.seed, data_seed=args.seed,
    save_strategy="steps" if args.save_steps else "no", save_steps=args.save_steps or 500, save_total_limit=1,
    logging_steps=200, report_to="none",
    dataloader_num_workers=0 if os.name == "nt" else 2,   # Windows spawn would re-run this unguarded script
)
trainer = Trainer(model=model, args=targs, train_dataset=ds,
                  data_collator=DataCollatorForLanguageModeling(tok, mlm=True, mlm_probability=args.mlm_prob))
t0 = time.time()
trainer.train(resume_from_checkpoint=args.resume or None)
print(f"MLM done in {(time.time()-t0)/60:.1f} min")

os.makedirs(args.out, exist_ok=True)
trainer.save_model(args.out); tok.save_pretrained(args.out)
print("saved", args.out, "->", sorted(os.listdir(args.out)))
