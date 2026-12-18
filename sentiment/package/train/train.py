"""Train every model listed in model/blend_config.json (or --models) on the FULL train set and write them to model/.
test.csv is never read here.

  pip install -r requirements.txt
  python train/train.py --data ./data/train.csv --seed 42                 # all models in blend_config.json
  python train/train.py --data ./data/train.csv --models tfidf svm         # only the TF-IDF models (CPU, ~5 min)

Model types (blend_config.json "type"):
  sklearn_tfidf  -> train/sparse.py      (name must be one of: tfidf, svm)          CPU
  transformer    -> train/transformer.py (hyper-parameters from the config "train") GPU recommended
Blend weights / class multipliers in blend_config.json were chosen on a time-based validation split
(macro F1 on validation titles with max cosine similarity < 0.6 to the training part) -- see README 5.11.
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, SEED, load_train, full_train, seed_everything  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", default=os.path.join(ROOT, "data", "train.csv"))
p.add_argument("--model_dir", default=os.path.join(ROOT, "model"))
p.add_argument("--config", default=None, help="default: <model_dir>/blend_config.json")
p.add_argument("--models", nargs="*", default=None, help="subset of model names from the config")
p.add_argument("--seed", type=int, default=SEED)
args = p.parse_args()

seed_everything(args.seed)
cfg = json.load(open(args.config or os.path.join(args.model_dir, "blend_config.json"), encoding="utf-8"))
todo = [m for m in cfg["models"] if args.models is None or m["name"] in args.models]
assert todo, f"no models selected; config has {[m['name'] for m in cfg['models']]}"
trn = full_train(load_train(args.data))
print(f"train rows after title dedup: {len(trn)} | models: {[m['name'] for m in todo]}")

for m in todo:
    t0 = time.time(); seed_everything(args.seed); out = os.path.join(args.model_dir, m["path"])
    if m["type"] == "sklearn_tfidf":
        from sparse import train_sparse
        train_sparse(m["name"], trn, out, seed=args.seed)
    elif m["type"] == "transformer":
        from transformer import train_transformer
        train_transformer(trn, out, seed=args.seed, max_len=m.get("max_len", 64), **m.get("train", {}))
    else:
        raise ValueError(f"unknown model type {m['type']}")
    print(f"[{m['name']}] done in {time.time() - t0:.0f}s")
