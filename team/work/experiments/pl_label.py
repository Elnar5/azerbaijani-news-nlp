"""E5 pseudo-labels: score relevance-train relevant=0 titles with the sent_xlmrl_kd5 checkpoints (GPU, Modal).
Never touches test.csv. Titles equal (after clean_text) to any sentiment-train title are removed first.
Each fold model fold_k (trained WITHOUT fold k) scores the pool -> used only for fold k's train part (leak-free OOF);
the soup is scored too, for reference/agreement and for a final full-data model.
Run (cwd /vol/sentiment): python ../team/work/experiments/pl_label.py --src outputs/sent_xlmrl_kd5 --out team/work/exp/pl_probs.npz"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # team/work (cloud_train_student_kd.py)
from cloud_train_student_kd import UniversalClassifier, clean_text, tok_all, predict_dedup

ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--rel-train", type=Path, default=Path("../relevance/data/train.csv"))
ap.add_argument("--sent-train", type=Path, default=Path("data/sentiment_train.csv"))
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()

rel = pd.read_csv(args.rel_train)
sent_t = set(pd.read_csv(args.sent_train)["title"].map(clean_text))
pool = rel.loc[rel["relevant"] == 0, "title"].map(clean_text)
pool = pool[(pool != "") & ~pool.isin(sent_t)].drop_duplicates().tolist()
print(f"relevant=0 rows {int((rel.relevant == 0).sum()):,} -> unique pool {len(pool):,}", flush=True)

dev = torch.device("cuda")
probs = {}
for name in ["fold_0", "fold_1", "fold_2", "fold_3", "fold_4", "soup"]:
    d = args.src / name
    tok = AutoTokenizer.from_pretrained(d)
    cfg = AutoConfig.from_pretrained(d)
    m = UniversalClassifier(cfg, 3, AutoModel.from_config(cfg), pooling="cls_mean")
    m.load_state_dict(torch.load(d / "model_fp16.pt", map_location="cpu", weights_only=True), strict=True)
    m.float().to(dev).eval()
    ids = tok_all(tok, pool, 64)
    lg = predict_dedup(m, ids, tok.pad_token_id, 512, dev, torch.bfloat16, True, 3)
    p = torch.softmax(torch.tensor(lg), -1).numpy().astype(np.float32)
    probs[name] = p
    print(f"{name}: conf>=0.97 {(p.max(1) >= 0.97).mean():.3f} | argmax shares {np.bincount(p.argmax(1), minlength=3) / len(p)}", flush=True)
    del m; torch.cuda.empty_cache()
args.out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.out, titles=np.array(pool, dtype=object), **probs)
print(f"saved {args.out}")
