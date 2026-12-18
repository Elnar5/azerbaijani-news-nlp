"""Sentiment inference: CPU only, offline, every model loaded from model/.

  python inference/predict.py --model model/ --input data/test.csv --output submission.csv

model/blend_config.json drives everything (which models, weights, class multipliers):
  {"labels": ["Neqativ","Neytral","Pozitiv"],
   "models": [{"name": "svm",   "type": "sklearn_tfidf", "path": "svm.joblib",  "weight": 0.45},
              {"name": "xlmrl", "type": "transformer",   "path": "xlmrl_full",  "weight": 0.50, "max_len": 64}],
   "multipliers": [1.0, 1.0, 1.0]}
optional per model "temperature": P_i <- softmax(log P_i / T_i)  (T chosen on validation, fixed here)
optional "blend": "prob" (default) -> sum_i w_i P_i ;  "logprob" -> softmax(sum_i w_i log P_i)
label = argmax(blended * multipliers)

Every test row is predicted independently from its own title: nothing is fitted on test (vectorizers, models and
blend settings are loaded as-is; batching/padding does not mix rows because of the attention mask).
Prints the parameter count of every component (constraint: <= 1,000,000,000 in total), peak RAM and run time.
"""
# ---- offline + CPU before any HF / torch import ----
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys, json, time, argparse, threading, platform
import numpy as np, pandas as pd, psutil, joblib
from scipy.sparse import hstack

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from text import LABELS, normalize  # noqa: E402

PARAM_LIMIT = 1_000_000_000
EPS = 1e-12


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def log_p(P):
    return np.log(np.clip(P, EPS, 1.0))


# ---------------- peak memory ----------------
class PeakRSS:
    """Peak resident memory of this process: OS counter where available + 50 ms sampling as a fallback."""
    def __init__(self):
        self.proc = psutil.Process(); self.peak = self.proc.memory_info().rss
        self._stop = threading.Event(); self._t = threading.Thread(target=self._run, daemon=True); self._t.start()
    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss); self._stop.wait(0.05)
    def stop(self):
        self._stop.set(); self._t.join()
        mi = self.proc.memory_info(); os_peak = getattr(mi, "peak_wset", 0)        # Windows
        try:
            import resource                                                          # Linux: KB, macOS: bytes
            r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            os_peak = max(os_peak, r if platform.system() == "Darwin" else r * 1024)
        except ImportError:
            pass
        return max(self.peak, os_peak, mi.rss)


# ---------------- parameter counting ----------------
def sklearn_params(obj):
    """Learned numbers of a saved TF-IDF model: classifier weights + biases (every calibrated fold) + calibrators,
    and the vectorizers' fitted idf vectors (counted too, conservatively)."""
    def clf_params(c):
        if hasattr(c, "calibrated_classifiers_"):                      # CalibratedClassifierCV
            n = 0
            for cc in c.calibrated_classifiers_:
                n += clf_params(cc.estimator)
                n += sum(np.size(cal.a_) + np.size(cal.b_) if hasattr(cal, "a_") else
                         sum(np.size(v) for v in vars(cal).values() if isinstance(v, np.ndarray))
                         for cal in cc.calibrators)
            return n
        return int(np.size(getattr(c, "coef_", 0)) + np.size(getattr(c, "intercept_", 0)))
    n_clf = clf_params(obj["clf"])
    n_idf = int(np.size(obj["word"].idf_) + np.size(obj["char"].idf_))
    return n_clf + n_idf, f"classifier {n_clf:,} + idf {n_idf:,}"


# ---------------- models ----------------
def predict_sklearn(path, titles):
    obj = joblib.load(path)
    if isinstance(obj, tuple):                                          # legacy (word, char, clf) tuple
        obj = {"word": obj[0], "char": obj[1], "clf": obj[2], "labels": LABELS}
    assert list(obj.get("labels", LABELS)) == LABELS
    t = pd.Series(titles).map(normalize)
    X = hstack([obj["word"].transform(t), obj["char"].transform(t)]).tocsr()   # transform only, never fit
    P = obj["clf"].predict_proba(X)
    assert list(obj["clf"].classes_) == list(range(len(LABELS)))
    n, note = sklearn_params(obj)
    return P, n, note


def predict_transformer(path, titles, max_len=64, batch_size=64, threads=None):
    import torch, inspect
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.set_num_threads(threads or os.cpu_count())
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval().to("cpu")
    n = sum(p.numel() for p in model.parameters())
    # class order of the checkpoint -> LABELS order
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    order = [next(i for i, l in id2label.items() if l == lab) for lab in LABELS] if set(id2label.values()) == set(LABELS) \
        else list(range(len(LABELS)))
    ok = set(inspect.signature(model.forward).parameters)                   # e.g. no token_type_ids for ModernBERT
    titles = list(titles); idx = np.argsort([len(t) for t in titles])      # length-sorted batches = faster on CPU
    P = np.zeros((len(titles), model.config.num_labels), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, len(idx), batch_size):
            b = idx[s:s + batch_size]
            enc = tok([titles[i] for i in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            logits = model(**{k: v for k, v in enc.items() if k in ok}).logits.float()
            P[b] = torch.softmax(logits, -1).numpy()
    del model
    return P[:, order], n, f"{type(tok).__name__}, max_len {max_len}"


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model/", help="folder with blend_config.json and all weights")
    ap.add_argument("--input", default="data/test.csv")
    ap.add_argument("--output", default="submission.csv")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--compare", default=None, help="optional: reference submission.csv to compare row by row")
    args = ap.parse_args()

    t0 = time.time(); mem = PeakRSS()
    cfg = json.load(open(os.path.join(args.model, "blend_config.json"), encoding="utf-8"))
    assert cfg.get("labels", LABELS) == LABELS, "label order mismatch"
    te = pd.read_csv(args.input)
    assert {"id", "title"} <= set(te.columns) and te.id.is_unique
    titles = te.title.fillna("").astype(str).values
    print(f"input: {args.input} ({len(te)} rows) | models: {[m['name'] for m in cfg['models'] if m['weight'] > 0]}")

    blend = cfg.get("blend", "prob"); assert blend in ("prob", "logprob"), blend
    P = np.zeros((len(te), len(LABELS))); params = []
    for m in cfg["models"]:
        if m["weight"] <= 0:
            print(f"  skip {m['name']} (weight 0, not loaded, not counted)"); continue
        t1 = time.time(); path = os.path.join(args.model, m["path"])
        if m["type"] == "sklearn_tfidf":
            Pm, n, note = predict_sklearn(path, titles)
        elif m["type"] == "transformer":
            Pm, n, note = predict_transformer(path, titles, m.get("max_len", 64), m.get("batch_size", 64), args.threads)
        else:
            raise ValueError(m["type"])
        assert Pm.shape == P.shape and np.isfinite(Pm).all()
        T = float(m.get("temperature", 1.0))
        if T != 1.0: Pm = softmax(log_p(Pm) / T)                       # fixed temperature from validation
        P += m["weight"] * (Pm if blend == "prob" else log_p(Pm)); params.append((m["name"], m["path"], n, note))
        print(f"  {m['name']:10s} weight {m['weight']:.2f} T {T:.3f} | {time.time() - t1:6.1f}s | params {n:,} ({note})")
    if blend == "logprob": P = softmax(P)

    mult = np.asarray(cfg.get("multipliers", [1.0] * len(LABELS)), dtype=float)
    sub = pd.DataFrame({"id": te.id.values, "label": np.array(LABELS)[(P * mult).argmax(1)]})
    assert len(sub) == len(te) and (sub.id.values == te.id.values).all() and set(sub.label) <= set(LABELS)
    sub.to_csv(args.output, index=False)

    total = sum(n for _, _, n, _ in params)
    print("\nPARAMETERS (design constraint: <= 1,000,000,000)")
    print(f"  {'component':12s} {'model / checkpoint':28s} {'parameters':>15s}")
    for name, path, n, _ in params: print(f"  {name:12s} {path:28s} {n:15,d}")
    print(f"  {'TOTAL':12s} {'':28s} {total:15,d}  {'OK' if total <= PARAM_LIMIT else '!!! OVER LIMIT !!!'}")
    peak = mem.stop()
    print(f"\npeak RAM: {peak / 2**30:.2f} GiB ({peak / 1e9:.2f} GB) | wall time: {time.time() - t0:.1f}s | "
          f"CPU threads: {args.threads or os.cpu_count()} | {platform.platform()}")
    print(f"saved {args.output} | label shares: {sub.label.value_counts(normalize=True).round(3).to_dict()}")
    if args.compare:
        ref = pd.read_csv(args.compare)
        same = (ref.set_index("id").loc[sub.id].label.values == sub.label.values).mean()
        print(f"compare with {args.compare}: {same:.4%} identical labels, same id order: {(ref.id.values == sub.id.values).all()}")
    assert total <= PARAM_LIMIT, "parameter limit exceeded"


if __name__ == "__main__":
    main()
