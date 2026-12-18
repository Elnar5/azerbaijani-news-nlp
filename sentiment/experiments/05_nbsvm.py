"""Sentiment: NB-SVM (Wang & Manning 2012, NB-LR variant) on the same TF-IDF features as 01_tfidf.py.
One-vs-rest: for each class c, r_c = log((p_c/|p_c|_1) / (q_c/|q_c|_1)) from TRAIN features only,
then a binary LogisticRegression on X .* r_c. Per-class probabilities are renormalized to sum to 1.
Usage: python 05_nbsvm.py            (sweep C on val, then save oof/{val,test}_nbsvm.csv)
       python 05_nbsvm.py --C 4"""
# EXPERIMENT (not used in the final submissions). Run from sentiment/: python experiments/05_nbsvm.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # sentiment/ (common.py)
import argparse, time
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from common import load, time_split, seed_everything, SEED, L2I, TARGET, LABELS
from tfidf_common import Feats, macro_f1, run

p = argparse.ArgumentParser(); p.add_argument("--C", type=float, default=None); args = p.parse_args()


class NBLR:
    def __init__(self, C=4.0, alpha=1.0):
        self.C, self.alpha = C, alpha

    def fit(self, X, y):
        self.r, self.m = [], []
        for k in range(len(LABELS)):
            yk = (y == k).astype(int)
            p = self.alpha + X[yk == 1].sum(0); q = self.alpha + X[yk == 0].sum(0)
            r = csr_matrix(np.log((p / p.sum()) / (q / q.sum())))
            m = LogisticRegression(C=self.C, max_iter=3000, random_state=SEED)
            m.fit(X.multiply(r).tocsr(), yk)
            self.r.append(r); self.m.append(m)
        return self

    def predict_proba(self, X):
        P = np.column_stack([m.predict_proba(X.multiply(r).tocsr())[:, 1] for r, m in zip(self.r, self.m)])
        return P / P.sum(1, keepdims=True)


if __name__ == "__main__":
    seed_everything(); C = args.C
    if C is None:
        tr, _ = load(); a, b = time_split(tr); f = Feats()
        Xa, Xb = f.fit_transform(a.title), f.transform(b.title)
        ya, yb = a[TARGET].map(L2I).values, b[TARGET].map(L2I).values
        res = {}
        for c in [8, 16, 32, 64, 128]:
            t0 = time.time(); m = NBLR(C=c).fit(Xa, ya)
            res[c] = macro_f1(yb, m.predict_proba(Xb)); print(f"  C={c:<3} val F1={res[c]:.4f} ({time.time()-t0:.0f}s)")
        C = max(res, key=res.get); print(f"best C={C}"); del Xa, Xb
    run("nbsvm", lambda: NBLR(C=C))
