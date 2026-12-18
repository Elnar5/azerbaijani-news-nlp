"""Relevance: TF-IDF (same features as 01_tfidf.py) + LinearSVC, probabilities via CalibratedClassifierCV
(sigmoid, 5-fold internal CV on the TRAIN part only), as in sentiment/04_svm.py.
C is chosen on the time_split validation by NOVEL F1 (common.val_novel); plain val F1 is only reported.
Usage: python 04_svm.py            (sweep C on val, then fit best C and save oof/{val,test}_svm.csv)
       python 04_svm.py --C 0.3    (skip sweep)"""
import os, time, argparse, importlib, joblib
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from common import load, time_split, full_train, normalize, seed_everything, val_sim_cached, f1_sweep, \
    NOVEL_SIM, OOF, SEED

make_vecs = importlib.import_module("01_tfidf").make_vecs   # identical word(1-2) + char_wb(2-5) features
TH = np.arange(0.2, 0.71, 0.01)


def make(C):
    return CalibratedClassifierCV(LinearSVC(C=C, max_iter=5000, random_state=SEED), method="sigmoid", cv=5)


def feats(train_texts, *others):
    w, c = make_vecs(); t = pd.Series(train_texts).map(normalize)
    X = hstack([w.fit_transform(t), c.fit_transform(t)]).tocsr()
    outs = [hstack([w.transform(o), c.transform(o)]).tocsr() for o in (pd.Series(x).map(normalize) for x in others)]
    return (w, c), X, outs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--C", type=float, default=None); args = p.parse_args()
    seed_everything(); os.makedirs(OOF, exist_ok=True); t0 = time.time()
    tr, te = load(); a, b = time_split(tr)
    nov = val_sim_cached(a, b) < NOVEL_SIM; y = b.relevant.values
    print(f"train part {len(a)} | val {len(b)} | novel val {nov.sum()} ({nov.mean():.1%})")
    _, Xa, (Xb,) = feats(a.title, b.title)

    grid = [args.C] if args.C is not None else [0.1, 0.3, 0.8, 1.5]
    res = {}
    for C in grid:
        t1 = time.time(); m = make(C).fit(Xa, a.relevant.values); pv = m.predict_proba(Xb)[:, 1]
        fn, fo = f1_sweep(y[nov], pv[nov], TH), f1_sweep(y, pv, TH)
        res[C] = (fn.max(), pv)
        print(f"  C={C:<4} novel F1={fn.max():.4f} @th={TH[fn.argmax()]:.2f} | old F1={fo.max():.4f} @th={TH[fo.argmax()]:.2f}"
              f"  ({time.time()-t1:.0f}s)")
    C = max(res, key=lambda k: res[k][0]); print(f"best C={C} (by novel F1)")
    pd.DataFrame({"id": b.id, "relevant": y, "p": res[C][1]}).to_csv(f"{OOF}/val_svm.csv", index=False)
    del Xa, Xb, res

    full = full_train(tr); vecs, Xf, (Xt,) = feats(full.title, te.title)
    m = make(C).fit(Xf, full.relevant.values)
    pd.DataFrame({"id": te.id, "p": m.predict_proba(Xt)[:, 1]}).to_csv(f"{OOF}/test_svm.csv", index=False)
    joblib.dump((vecs, m), f"{OOF}/svm.joblib")
    print(f"done in {time.time()-t0:.0f}s")
