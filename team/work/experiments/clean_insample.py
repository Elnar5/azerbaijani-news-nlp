"""E2b (leak-free cleaning): for every fold k, the fold_k model of sent_xlmrl_kd5 (trained only on folds != k) scores the
true-class probability of fold k's TRAIN rows; the lowest 4% of those rows are dropped from fold k's train part only.
Fold k's val labels are never used to decide which rows are dropped (unlike cleaning with the global OOF).
Run (cwd /vol/sentiment): python ../team/work/experiments/clean_insample.py --src outputs/sent_xlmrl_kd5 --out team/work/exp/xlmrl_cleanb_drop.csv"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # team/work (cloud_train_student_kd.py)
from cloud_train_student_kd import UniversalClassifier, clean_text, tok_all, predict_dedup, C2I

ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--frac", type=float, default=0.04)
args = ap.parse_args()

tr = pd.read_csv("data/sentiment_train.csv")
folds = pd.read_csv("../team/work/splits/sentiment_neardup_folds.csv")["fold"].to_numpy()
texts = tr["title"].map(clean_text).tolist(); y = tr["sentiment"].map(C2I).to_numpy()
dev = torch.device("cuda"); parts = []
for k in sorted(set(folds)):
    d = args.src / f"fold_{k}"
    tok = AutoTokenizer.from_pretrained(d); cfg = AutoConfig.from_pretrained(d)
    m = UniversalClassifier(cfg, 3, AutoModel.from_config(cfg), pooling="cls_mean")
    m.load_state_dict(torch.load(d / "model_fp16.pt", map_location="cpu", weights_only=True), strict=True)
    m.float().to(dev).eval()
    rows = np.where(folds != k)[0]
    lg = predict_dedup(m, tok_all(tok, [texts[i] for i in rows], 64), tok.pad_token_id, 512, dev, torch.bfloat16, True, 3)
    p = torch.softmax(torch.tensor(lg), -1).numpy()
    pt = p[np.arange(len(rows)), y[rows]]
    n = int(round(args.frac * len(rows))); sel = np.argsort(pt, kind="stable")[:n]
    parts.append(pd.DataFrame({"id": tr["id"].to_numpy()[rows[sel]], "fold": k, "p_true": pt[sel]}))
    print(f"fold {k}: train rows {len(rows):,} -> drop {n:,} (max p_true {pt[sel].max():.4f})", flush=True)
    del m; torch.cuda.empty_cache()
pd.concat(parts).to_csv(args.out, index=False); print(f"saved {args.out}")
