"""Shared TF-IDF features + I/O for the sparse-model scripts (04_svm.py, 05_nbsvm.py, 06_lr_tune.py).
Vectorizers are fitted ONLY on the training texts passed to `fit`; test/val texts are only transformed."""
import os, time
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from common import load, time_split, full_train, normalize, seed_everything, OOF, LABELS, L2I, TARGET


class Feats:
    """word(1..w_max) + char_wb(c_min..c_max), same defaults as 01_tfidf.py."""
    def __init__(self, word=(1, 2), char=(2, 5), char_max_features=500_000):
        self.w = TfidfVectorizer(ngram_range=word, min_df=2, sublinear_tf=True)
        self.c = TfidfVectorizer(analyzer="char_wb", ngram_range=char, min_df=3, sublinear_tf=True,
                                 max_features=char_max_features)

    def fit_transform(self, texts):
        t = pd.Series(texts).map(normalize)
        return hstack([self.w.fit_transform(t), self.c.fit_transform(t)]).tocsr()

    def transform(self, texts):
        t = pd.Series(texts).map(normalize)
        return hstack([self.w.transform(t), self.c.transform(t)]).tocsr()


def save(ids, P, path, y=None):
    d = pd.DataFrame(P, columns=[f"p_{l}" for l in LABELS]); d.insert(0, "id", np.asarray(ids))
    if y is not None: d.insert(1, TARGET, np.asarray(y))
    d.to_csv(path, index=False)


def macro_f1(y, P):
    return f1_score(y, P.argmax(1), average="macro")


def run(tag, make_model, feats_kw=None):
    """Fit on time_split train part -> score val; refit on full train -> predict test. Saves oof files."""
    seed_everything(); os.makedirs(OOF, exist_ok=True); t0 = time.time(); feats_kw = feats_kw or {}
    tr, te = load(); a, b = time_split(tr)
    f = Feats(**feats_kw); Xa = f.fit_transform(a.title); Xb = f.transform(b.title)
    ya, yb = a[TARGET].map(L2I).values, b[TARGET].map(L2I).values
    print(f"[{tag}] train {Xa.shape} | val {Xb.shape[0]}")
    m = make_model(); m.fit(Xa, ya); pv = m.predict_proba(Xb)
    score = macro_f1(yb, pv)
    print(f"[{tag}] VAL macro-F1 (argmax) = {score:.4f}  ({time.time()-t0:.0f}s)")
    save(b.id, pv, f"{OOF}/val_{tag}.csv", b[TARGET])
    del Xa, Xb, m
    full = full_train(tr); f = Feats(**feats_kw); Xf = f.fit_transform(full.title); Xt = f.transform(te.title)
    m = make_model(); m.fit(Xf, full[TARGET].map(L2I).values)
    save(te.id, m.predict_proba(Xt), f"{OOF}/test_{tag}.csv")
    print(f"[{tag}] done in {time.time()-t0:.0f}s")
    return score
