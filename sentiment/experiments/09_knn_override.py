"""Legit kNN override: if the most similar TRAIN headline (char_wb(3,5) TF-IDF cosine, same as common.max_sim_to_train)
has similarity >= S, replace the model's label with that headline's label (majority label of the title).
OOF test on team/work/splits/sentiment_neardup_folds.csv: the vectorizer is fitted ONLY on the train folds' titles.
Test mode: vectorizer fitted on ALL train titles; test titles are only transformed (nothing is fitted on test).
Usage: python 09_knn_override.py oof
       python 09_knn_override.py apply <S> <sub.csv>"""
# EXPERIMENT (not used in the final submissions). Run from sentiment/: python experiments/09_knn_override.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # sentiment/ (common.py)
import sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

LABELS = ["Neqativ", "Neytral", "Pozitiv"]; L2I = {l: i for i, l in enumerate(LABELS)}
SS = [0.85, 0.90, 0.95]
A = "../team/work/arena/sentiment"


def title_labels(df):
    """unique train titles -> majority label (ties -> first seen)"""
    lab = df.groupby("title", sort=False).sentiment.agg(lambda s: s.value_counts().index[0])
    return lab.index.tolist(), lab.map(L2I).to_numpy()


def nearest(train_titles, query_titles, chunk=2000):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    Xt = v.fit_transform(pd.Series(train_titles).astype(str)).T.tocsr()
    Xq = v.transform(pd.Series(query_titles).astype(str))
    sim = np.zeros(Xq.shape[0]); arg = np.zeros(Xq.shape[0], np.int64)
    for i in range(0, Xq.shape[0], chunk):
        S = (Xq[i:i + chunk] @ Xt).toarray()
        arg[i:i + chunk] = S.argmax(1); sim[i:i + chunk] = S[np.arange(S.shape[0]), arg[i:i + chunk]]
    return sim, arg


def mf1(y, p): return f1_score(y, p, average="macro")


if sys.argv[1] == "oof":
    tr = pd.read_csv("data/train.csv"); folds = pd.read_csv("../team/work/splits/sentiment_neardup_folds.csv").fold.values
    y = tr.sentiment.map(L2I).values
    nb_sim = np.zeros(len(tr)); nb_lab = np.zeros(len(tr), np.int64)
    for f in range(5):
        va = folds == f
        tt, tl = title_labels(tr[~va])
        uq, inv = np.unique(tr.title[va].astype(str), return_inverse=True)   # each distinct val title scored once
        s, a = nearest(tt, uq)
        nb_sim[va] = s[inv]; nb_lab[va] = tl[a][inv]
    print(f"val rows with neighbour sim >= 0.85/0.90/0.95: " + " / ".join(f"{(nb_sim >= S).mean():.3%}" for S in SS))
    rows = []
    for tag in ["sent_xlmrl_kd5", "xlmrl_para"]:
        pred = np.load(f"{A}/{tag}/oof_logits.npy").argmax(1)
        base = [mf1(y[folds == f], pred[folds == f]) for f in range(5)]
        for S in SS:
            m = nb_sim >= S; p2 = np.where(m, nb_lab, pred)
            per = [mf1(y[folds == f], p2[folds == f]) for f in range(5)]
            d = np.array(per) - np.array(base)
            rows.append({"model": tag, "S": S, "F1_base": mf1(y, pred), "F1_knn": mf1(y, p2), "delta": mf1(y, p2) - mf1(y, pred),
                         "rows>=S": int(m.sum()), "changed": int((p2 != pred).sum()),
                         "changed_right": int(((p2 != pred) & (p2 == y)).sum()), "changed_wrong": int(((p2 != pred) & (pred == y)).sum()),
                         "folds_up": int((d > 0).sum()), "fold_deltas": " ".join(f"{x:+.4f}" for x in d)})
    r = pd.DataFrame(rows); pd.set_option("display.width", 250)
    print(r.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    r.to_csv("analysis/knn_override_oof.csv", index=False)

elif sys.argv[1] == "apply":
    S, src = float(sys.argv[2]), sys.argv[3]
    tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv"); sub = pd.read_csv(src)
    assert (sub.id.values == te.id.values).all()
    tt, tl = title_labels(tr)
    s, a = nearest(tt, te.title.astype(str).tolist())
    m = s >= S; new = np.where(m, np.array(LABELS)[tl[a]], sub.label.values)
    out = src.replace(".csv", f"_knn{S:g}.csv")
    pd.DataFrame({"id": te.id, "label": new}).to_csv(out, index=False)
    print(f"test rows with sim >= {S}: {m.sum():,} ({m.mean():.1%}) | labels changed: {(new != sub.label.values).sum():,} -> {out}")
