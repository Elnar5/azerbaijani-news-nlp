"""Sentiment: small tuning grid for TF-IDF + multinomial LogReg (01_tfidf.py is left unchanged).
Grid: C in {5,10,20,40} x word ngram {(1,2),(1,3)} x char_wb {(2,5),(1,6)} -- scored on time_split val only.
The best config is refit (train part -> val, full train -> test) and saved as tag `lrtune`.
Features are built once per (word, char) config and reused across C to save time/RAM."""
# EXPERIMENT (not used in the final submissions). Run from sentiment/: python experiments/06_lr_tune.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # sentiment/ (common.py)
import time, json
from sklearn.linear_model import LogisticRegression
from common import load, time_split, seed_everything, SEED, L2I, TARGET
from tfidf_common import Feats, macro_f1, run

CS = [5, 10, 20, 40]
WORDS = [(1, 2), (1, 3)]
CHARS = [(2, 5), (1, 6)]

if __name__ == "__main__":
    seed_everything(); tr, _ = load(); a, b = time_split(tr)
    ya, yb = a[TARGET].map(L2I).values, b[TARGET].map(L2I).values
    res = []
    for w in WORDS:
        for ch in CHARS:
            f = Feats(word=w, char=ch); Xa, Xb = f.fit_transform(a.title), f.transform(b.title)
            for C in CS:
                t0 = time.time(); m = LogisticRegression(C=C, max_iter=3000, random_state=SEED).fit(Xa, ya)
                s = macro_f1(yb, m.predict_proba(Xb)); res.append((s, C, w, ch))
                print(f"  word={w} char_wb={ch} C={C:<3} val F1={s:.4f} ({time.time()-t0:.0f}s)", flush=True)
            del Xa, Xb, f
    res.sort(reverse=True)
    print("TOP-5:"); [print(f"  {s:.4f}  C={C} word={w} char_wb={ch}") for s, C, w, ch in res[:5]]
    s, C, w, ch = res[0]
    json.dump({"C": C, "word": w, "char": ch, "val_f1": s}, open("oof/lrtune_best.json", "w"))
    run("lrtune", lambda: LogisticRegression(C=C, max_iter=3000, random_state=SEED), {"word": w, "char": ch})
