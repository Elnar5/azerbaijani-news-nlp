"""TF-IDF (word 1-2 + char_wb 2-5) + Logistic Regression.
Fitted ONLY on train (constraint: no fitting on test). Saves val + test probabilities for blending."""
import os, time, joblib
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from common import load, time_split, full_train, normalize, seed_everything, OOF, SEED

C = 8.0


def make_vecs():
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=400_000)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=600_000)
    return w, c


def fit_predict(train_df, pred_texts):
    w, c = make_vecs()
    t = train_df.title.map(normalize)
    X = hstack([w.fit_transform(t), c.fit_transform(t)]).tocsr()
    m = LogisticRegression(C=C, max_iter=3000, solver="liblinear", random_state=SEED)
    m.fit(X, train_df.relevant.values)
    outs = []
    for texts in pred_texts:
        tt = pd.Series(texts).map(normalize)
        outs.append(m.predict_proba(hstack([w.transform(tt), c.transform(tt)]).tocsr())[:, 1])
    return (w, c, m), outs


if __name__ == "__main__":
    seed_everything(); os.makedirs(OOF, exist_ok=True); t0 = time.time()
    tr, te = load()
    a, b = time_split(tr)
    _, (pv,) = fit_predict(a, [b.title])
    best = max((f1_score(b.relevant, pv > th, average="macro"), th) for th in np.arange(0.2, 0.7, 0.01))
    print(f"VAL macro-F1 @0.5={f1_score(b.relevant, pv > 0.5, average='macro'):.4f}  best={best[0]:.4f} @th={best[1]:.2f}  ({time.time()-t0:.0f}s)")
    pd.DataFrame({"id": b.id, "relevant": b.relevant, "p": pv}).to_csv(f"{OOF}/val_tfidf.csv", index=False)

    # refit on all (deduped) train, predict test
    model, (pt,) = fit_predict(full_train(tr), [te.title])
    pd.DataFrame({"id": te.id, "p": pt}).to_csv(f"{OOF}/test_tfidf.csv", index=False)
    joblib.dump(model, f"{OOF}/tfidf_lr.joblib")
    print(f"done in {time.time()-t0:.0f}s")
