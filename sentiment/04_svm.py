"""Sentiment: TF-IDF (same features as 01_tfidf.py) + LinearSVC, probabilities via CalibratedClassifierCV
(sigmoid, 5-fold internal CV on the TRAIN part only). C is chosen on the time_split validation.
Usage: python 04_svm.py            (sweep C on val, then fit best C and save oof/{val,test}_svm.csv)
       python 04_svm.py --C 0.3    (skip sweep)"""
import argparse, time
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from common import load, time_split, seed_everything, SEED, L2I, TARGET
from tfidf_common import Feats, macro_f1, run

p = argparse.ArgumentParser(); p.add_argument("--C", type=float, default=None); args = p.parse_args()


def make(C):
    return lambda: CalibratedClassifierCV(LinearSVC(C=C, max_iter=5000, random_state=SEED), method="sigmoid", cv=5)


if __name__ == "__main__":
    seed_everything(); C = args.C
    if C is None:
        tr, _ = load(); a, b = time_split(tr); f = Feats()
        Xa, Xb = f.fit_transform(a.title), f.transform(b.title)
        ya, yb = a[TARGET].map(L2I).values, b[TARGET].map(L2I).values
        res = {}
        for c in [0.4, 0.8, 1.5, 3.0, 6.0]:
            t0 = time.time(); m = make(c)(); m.fit(Xa, ya)
            res[c] = macro_f1(yb, m.predict_proba(Xb)); print(f"  C={c:<5} val F1={res[c]:.4f} ({time.time()-t0:.0f}s)")
        C = max(res, key=res.get); print(f"best C={C}"); del Xa, Xb
    run("svm", make(C))
