"""kNN override on the time_split validation (80% split xlmrl), then (optionally) on a submission file.
Neighbour = most similar TRAIN-PART headline by char_wb(2,5) TF-IDF cosine (vectorizer fitted on the train part only);
if similarity >= S the prediction is replaced by that headline's label (majority over its train rows).
S is chosen on val Macro F1 only (novel F1 shown as a guard). For test: vectorizer fitted on ALL sentiment train,
test titles only transformed; S is the one chosen on val (never looked up on test).
Usage: python 10_knn_timesplit.py val
       python 10_knn_timesplit.py apply <S> <sub.csv>"""
import sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from common import load, time_split, VAL_QUANTILE, LABELS, L2I, NOVEL_SIM

SS = [0.80, 0.85, 0.90, 0.95]


def title_labels(rows):
    lab = rows.groupby("title", sort=False).sentiment.agg(lambda s: s.value_counts().index[0])
    return lab.index.tolist(), lab.map(L2I).to_numpy()


def nearest(train_titles, query_titles, chunk=2000):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
    Xt = v.fit_transform(pd.Series(train_titles).astype(str)).T.tocsr()
    Xq = v.transform(pd.Series(query_titles).astype(str))
    sim = np.zeros(Xq.shape[0]); arg = np.zeros(Xq.shape[0], np.int64)
    for i in range(0, Xq.shape[0], chunk):
        S = (Xq[i:i + chunk] @ Xt).toarray()
        arg[i:i + chunk] = S.argmax(1); sim[i:i + chunk] = S[np.arange(S.shape[0]), arg[i:i + chunk]]
    return sim, arg


def mf1(y, p): return f1_score(y, p, average="macro") if len(y) else float("nan")


if sys.argv[1] == "val":
    tr, _ = load(); a, b = time_split(tr)
    cut = tr.id.quantile(VAL_QUANTILE); tt, tl = title_labels(tr[tr.id <= cut])      # train part rows only
    v = pd.read_csv("oof/val_xlmrl.csv"); assert (v.id.values == b.id.values).all()
    sim3 = pd.read_csv("oof/val_sim.csv").set_index("id").sim.reindex(v.id).values        # novel definition (char 3-5)
    y = v.sentiment.map(L2I).values; pred = v[[f"p_{l}" for l in LABELS]].values.argmax(1)
    s, idx = nearest(tt, b.title.tolist()); nb = tl[idx]
    grp = {"novel": sim3 < NOVEL_SIM, "mid": (sim3 >= NOVEL_SIM) & (sim3 < 0.8), "fam": sim3 >= 0.8}
    rows = [{"S": "none", "val_F1": mf1(y, pred), **{f"{g}_F1": mf1(y[m], pred[m]) for g, m in grp.items()}, "rows>=S": 0, "changed": 0, "right": 0, "wrong": 0}]
    for S in SS:
        m = s >= S; p2 = np.where(m, nb, pred); ch = p2 != pred
        rows.append({"S": S, "val_F1": mf1(y, p2), **{f"{g}_F1": mf1(y[g_m], p2[g_m]) for g, g_m in grp.items()},
                     "rows>=S": int(m.sum()), "changed": int(ch.sum()), "right": int((ch & (p2 == y)).sum()), "wrong": int((ch & (pred == y)).sum())})
    r = pd.DataFrame(rows); r.to_csv("analysis/knn_timesplit_val.csv", index=False)
    print(f"val {len(v):,} titles"); print(r.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    best = r.iloc[1:].sort_values("val_F1", ascending=False).iloc[0]
    print(f"best S on val: {best.S} (val F1 {best.val_F1:.4f} vs none {r.val_F1[0]:.4f})")

elif sys.argv[1] == "apply":
    S, src = float(sys.argv[2]), sys.argv[3]
    tr, te = load(); sub = pd.read_csv(src)
    assert len(sub) == len(te) and (sub.id.values == te.id.values).all() and sub.label.isin(LABELS).all()
    tt, tl = title_labels(tr)
    s, idx = nearest(tt, te.title.astype(str).tolist())
    m = s >= S; new = np.where(m, np.array(LABELS)[tl[idx]], sub.label.values)
    out = "subs/" + src.replace("\\", "/").split("/")[-1].replace(".csv", f"_knn{S:g}.csv")
    pd.DataFrame({"id": te.id, "label": new}).to_csv(out, index=False)
    print(f"test rows with sim >= {S}: {m.sum():,} ({m.mean():.1%}) | labels changed: {(new != sub.label.values).sum():,} "
          f"({(new != sub.label.values).mean():.2%}) -> {out}")
