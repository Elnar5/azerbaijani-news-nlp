"""Sparse models in the team/ format (team/work/auto_ensemble.py manifest).
5-fold OOF logits on team/work/splits/sentiment_neardup_folds.csv: in every fold the TF-IDF vectorizers and the
model are fitted ONLY on that fold's train part (dedup by title, first label kept as in common.full_train);
then one refit on the full (dedup) train -> test logits. Test is only transformed, never fitted.
Logits = decision_function (LogReg: multinomial scores, LinearSVC: one-vs-rest margins).

Output: team/work/arena/sentiment/{tag}_oof.npy (99,232 x 3, train.csv row order), {tag}_test.npy (45,808 x 3),
        team/work/arena/sentiment/{tag}_meta.json (params, OOF macro F1).
Usage: python 08_team_sparse_oof.py [tfidf] [svm]"""
import json, os, sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from common import load, seed_everything, SEED, L2I, TARGET
from tfidf_common import Feats

FOLDS = "../team/work/splits/sentiment_neardup_folds.csv"
OUT = "../team/work/arena/sentiment"
MODELS = {
    "tfidf": lambda: LogisticRegression(C=10.0, max_iter=3000, random_state=SEED),
    "svm": lambda: LinearSVC(C=3.0, max_iter=5000, random_state=SEED),
}


def fit_predict(make, train_df, pred_titles):
    d = train_df.drop_duplicates("title")
    f = Feats(); X = f.fit_transform(d.title)
    m = make(); m.fit(X, d[TARGET].map(L2I).values)
    return m.decision_function(f.transform(pred_titles)), m


if __name__ == "__main__":
    seed_everything(); os.makedirs(OUT, exist_ok=True)
    tr, te = load()
    sp = pd.read_csv(FOLDS)
    assert (sp.id.values == tr.id.values).all(), "fold file must follow train.csv row order"
    folds = sp.fold.values; y = tr[TARGET].map(L2I).values
    for tag in (sys.argv[1:] or list(MODELS)):
        t0 = time.time(); oof = np.zeros((len(tr), 3), np.float32)
        for k in sorted(np.unique(folds)):
            va = folds == k
            oof[va], _ = fit_predict(MODELS[tag], tr[~va], tr.title[va])
            print(f"[{tag}] fold {k}: F1={f1_score(y[va], oof[va].argmax(1), average='macro'):.4f} ({time.time()-t0:.0f}s)", flush=True)
        f1 = f1_score(y, oof.argmax(1), average="macro")
        test, m = fit_predict(MODELS[tag], tr, te.title)
        params = int(m.coef_.size + m.intercept_.size)
        np.save(f"{OUT}/{tag}_oof.npy", oof); np.save(f"{OUT}/{tag}_test.npy", test.astype(np.float32))
        json.dump({"tag": tag, "params": params, "oof_f1": round(f1, 5), "seconds": round(time.time() - t0)},
                  open(f"{OUT}/{tag}_meta.json", "w"), indent=2)
        print(f"[{tag}] OOF F1={f1:.4f} | params={params:,} | test {test.shape} | {time.time()-t0:.0f}s", flush=True)
