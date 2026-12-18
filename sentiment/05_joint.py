"""Joint 4-class model for BOTH tasks: 0 = not relevant, 1 = Pozitiv, 2 = Neytral, 3 = Neqativ.
GPU (Colab). One encoder; relevance and sentiment probabilities are derived from the same softmax:
  relevance  p = P1 + P2 + P3
  sentiment  p_k = P_k / (P1 + P2 + P3),  k in {Pozitiv, Neytral, Neqativ}

DATA: ../relevance/data/train.csv (all rows) joined by id with data/train.csv sentiment labels
(every relevant=1 id has exactly one sentiment label; relevant=0 ids have none). Dedup by title.
test.csv is only PREDICTED (never fitted on): every test row is scored independently from its own title.

SPLIT (validation mode): both projects' common.time_split (same code, each on its own train.csv).
The joint train part excludes EVERY id and EVERY title of the relevance val AND the sentiment val
(the sentiment val ids are a subset of the relevance val, but both are excluded explicitly), so there is no leak.
  relevance val -> ../relevance/oof/val_<tag>.csv   (id,relevant,p)
  sentiment val -> oof/val_<tag>.csv                (id,sentiment,p_Neqativ,p_Neytral,p_Pozitiv)
  test          -> ../relevance/oof/test_<tag>.csv + oof/test_<tag>.csv   (with --full: test_<tag>_full.csv)

Usage:
  python 05_joint.py                                   # xlm-roberta-large, lr 2e-5, bs 32, 3 epochs
  python 05_joint.py --model ckpt/xlmrl_dapt --tag joint_dapt
  python 05_joint.py --full                            # all train rows, test only
transformers 5.x compatible (integer warmup_steps, no warmup_ratio). Loss: --focal_gamma (0 = CE, 2.0 = focal),
--label_smoothing (default 0). Tokenizer outputs the model does not accept (token_type_ids) are dropped.
"""
import os, math, argparse, time, shutil
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from sklearn.metrics import f1_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments,
                          Trainer, DataCollatorWithPadding)
from common import time_split, seed_everything, OOF, DATA, SEED, LABELS, TARGET
from train_utils import LossTrainer, model_inputs

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--model", default="xlm-roberta-large")
p.add_argument("--tag", default="joint")
p.add_argument("--relevance_dir", default=os.path.join(HERE, "..", "relevance"))
p.add_argument("--epochs", type=float, default=3)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--max_len", type=int, default=64)
p.add_argument("--warmup", type=float, default=0.06)
p.add_argument("--bf16", action="store_true", help="bf16 mixed precision instead of fp16 (H100/A100)")
p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4,
               help="DataLoader workers (default 4; 0 on Windows, where spawn re-runs this unguarded script)")
p.add_argument("--seed", type=int, default=SEED)
p.add_argument("--full", action="store_true")
p.add_argument("--focal_gamma", type=float, default=0.0, help="0 = cross-entropy, 2.0 = focal loss")
p.add_argument("--label_smoothing", type=float, default=0.0)
p.add_argument("--limit", type=int, default=0, help="use only N train titles (smoke test)")
p.add_argument("--save_steps", type=int, default=2000, help="intermediate checkpoints for --resume (0 = off)")
p.add_argument("--resume", action="store_true")
args = p.parse_args()
seed_everything(args.seed)

JOINT = ["not_relevant", "Pozitiv", "Neytral", "Neqativ"]           # class ids 0..3
S2J = {"Pozitiv": 1, "Neytral": 2, "Neqativ": 3}
SENT_COLS = [JOINT.index(l) for l in LABELS]                         # LABELS order: Neqativ, Neytral, Pozitiv
REL_OOF = os.path.join(args.relevance_dir, "oof")
os.makedirs(OOF, exist_ok=True); os.makedirs(REL_OOF, exist_ok=True)

# ---------------- data ----------------
R = pd.read_csv(os.path.join(args.relevance_dir, "data", "train.csv"))        # id,title,relevant
S = pd.read_csv(os.path.join(DATA, "train.csv"))                              # id,title,sentiment
te = pd.read_csv(os.path.join(DATA, "test.csv"))                              # == relevance test.csv
rte = pd.read_csv(os.path.join(args.relevance_dir, "data", "test.csv"))
assert (rte.id.values == te.id.values).all(), "relevance and sentiment test.csv differ"
J = R.merge(S[["id", TARGET]], on="id", how="left")
assert J.loc[J.relevant == 1, TARGET].notna().all() and J.loc[J.relevant == 0, TARGET].isna().all()
J["y"] = np.where(J.relevant == 0, 0, J[TARGET].map(S2J).fillna(0)).astype(int)

if args.full:
    trn, rb, sb = J.drop_duplicates("title").reset_index(drop=True), None, None
else:
    _, rb = time_split(R)                 # relevance val (same function/code as relevance/common.py)
    _, sb = time_split(S)                 # sentiment val
    ex_ids, ex_titles = set(rb.id) | set(sb.id), set(rb.title) | set(sb.title)
    trn = J[~J.id.isin(ex_ids) & ~J.title.isin(ex_titles)].drop_duplicates("title").reset_index(drop=True)
    assert not set(trn.title) & ex_titles and not set(trn.id) & ex_ids
    rb = rb.merge(J[["id", "y"]], on="id", how="left")   # 4-class labels for per-epoch monitoring
    print(f"relevance val {len(rb)} | sentiment val {len(sb)} (in relevance val: {sb.id.isin(rb.id).sum()})")
if args.limit: trn = trn.sample(args.limit, random_state=args.seed).reset_index(drop=True)
print(f"joint train {len(trn)} | classes {trn.y.value_counts().sort_index().to_dict()}")

# ---------------- model ----------------
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(
    args.model, num_labels=4, id2label=dict(enumerate(JOINT)), label2id={l: i for i, l in enumerate(JOINT)},
    ignore_mismatched_sizes=True)   # a start checkpoint with a different head (e.g. 3-class) gets a fresh 4-class head
print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.0f}M | "
      f"loss: {'focal g=' + str(args.focal_gamma) if args.focal_gamma else 'CE'} ls={args.label_smoothing}")


class DS(Dataset):
    def __init__(self, texts, labels=None):
        self.enc = model_inputs(model, tok(list(texts), truncation=True, max_length=args.max_len)); self.labels = labels
    def __len__(self): return len(self.enc["input_ids"])
    def __getitem__(self, i):
        d = {k: v[i] for k, v in self.enc.items()}
        if self.labels is not None: d["labels"] = int(self.labels[i])
        return d


def softmax(x): x = x - x.max(1, keepdims=True); e = np.exp(x); return e / e.sum(1, keepdims=True)


def metrics(ev):
    P = softmax(ev.predictions.astype(np.float64)); y = ev.label_ids
    rel = f1_score(y > 0, P[:, 1:].sum(1) > 0.5, average="macro")
    m = y > 0
    sen = f1_score(y[m], P[m][:, 1:].argmax(1) + 1, average="macro")
    return {"rel_f1": rel, "sent_f1": sen}


@torch.no_grad()
def predict(texts, bs=256):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mdl = trainer.model.eval().to(dev); out = []
    for i in range(0, len(texts), bs):
        enc = tok(list(texts[i:i + bs]), truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to(dev)
        out.append(torch.softmax(mdl(**model_inputs(mdl, enc)).logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def rel_p(P): return P[:, 1:].sum(1)
def sent_p(P): Q = P[:, SENT_COLS]; return Q / Q.sum(1, keepdims=True)
def save_sent(ids, P, path, y=None):
    d = pd.DataFrame(sent_p(P), columns=[f"p_{l}" for l in LABELS]); d.insert(0, "id", np.asarray(ids))
    if y is not None: d.insert(1, TARGET, np.asarray(y))
    d.to_csv(path, index=False)


steps = math.ceil(len(trn) / args.bs) * args.epochs
warmup = int(args.warmup * steps)                     # int, transformers 5.x has no warmup_ratio
suffix = "_full" if args.full else ""
out_dir = f"ckpt/{args.tag}{suffix}"; tmp_dir = out_dir + "_tmp"
print(f"steps ~{steps:.0f} | warmup {warmup}")
targs = TrainingArguments(
    output_dir=tmp_dir, num_train_epochs=args.epochs, learning_rate=args.lr,
    per_device_train_batch_size=args.bs, per_device_eval_batch_size=256,
    warmup_steps=warmup, weight_decay=0.01, lr_scheduler_type="linear",
    fp16=torch.cuda.is_available() and not args.bf16, bf16=args.bf16,
    seed=args.seed, data_seed=args.seed,
    eval_strategy="no" if args.full else "epoch",
    save_strategy="steps" if args.save_steps else "no", save_steps=args.save_steps or 500, save_total_limit=1,
    logging_steps=200, report_to="none",
    dataloader_num_workers=args.workers,
)
trainer = LossTrainer(model=model, args=targs, focal_gamma=args.focal_gamma, label_smoothing=args.label_smoothing, train_dataset=DS(trn.title.values, trn.y.values),
                  eval_dataset=None if args.full else DS(rb.title.values, rb.y.values),
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=None if args.full else metrics)
t0 = time.time(); trainer.train(resume_from_checkpoint=args.resume or None)
print(f"trained in {(time.time()-t0)/60:.1f} min")
trainer.save_model(out_dir); tok.save_pretrained(out_dir)
shutil.rmtree(tmp_dir, ignore_errors=True)

# ---------------- outputs ----------------
if not args.full:
    Pv = predict(rb.title.values)
    pd.DataFrame({"id": rb.id, "relevant": rb.relevant, "p": rel_p(Pv)}).to_csv(f"{REL_OOF}/val_{args.tag}.csv", index=False)
    Ps = pd.DataFrame(Pv, index=rb.id).loc[sb.id].values        # sentiment val = subset of relevance val
    save_sent(sb.id, Ps, f"{OOF}/val_{args.tag}.csv", sb[TARGET])
    yr = rb.relevant.values; ys = sb[TARGET].map({l: i for i, l in enumerate(LABELS)}).values
    print(f"VAL relevance F1 @0.5 = {f1_score(yr, rel_p(Pv) > 0.5, average='macro'):.4f} | "
          f"sentiment F1 = {f1_score(ys, sent_p(Ps).argmax(1), average='macro'):.4f}  (old, all val rows)")
    # novel F1 from the projects' cached similarity files (train part + val only), if present
    for name, path, ids in [("relevance", f"{REL_OOF}/val_sim_q0.80.csv", rb.id), ("sentiment", f"{OOF}/val_sim.csv", sb.id)]:
        if os.path.exists(path) and set(pd.read_csv(path).id) >= set(ids):
            nov = pd.read_csv(path).set_index("id").loc[ids].sim.values < 0.6
            if name == "relevance":
                f = max(f1_score(yr[nov], rel_p(Pv)[nov] > t, average="macro") for t in np.arange(0.2, 0.71, 0.01))
                print(f"  NOVEL relevance F1 (best th) = {f:.4f}  [{nov.sum()} titles]")
            else:
                print(f"  NOVEL sentiment F1 = {f1_score(ys[nov], sent_p(Ps)[nov].argmax(1), average='macro'):.4f}  [{nov.sum()} titles]")

Pt = predict(te.title.values)
pd.DataFrame({"id": te.id, "p": rel_p(Pt)}).to_csv(f"{REL_OOF}/test_{args.tag}{suffix}.csv", index=False)
save_sent(te.id, Pt, f"{OOF}/test_{args.tag}{suffix}.csv")
print("saved", out_dir, "| relevance oof ->", REL_OOF, "| sentiment oof ->", OOF)
