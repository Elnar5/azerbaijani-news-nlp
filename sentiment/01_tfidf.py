"""Sentiment: TF-IDF (word 1-2 + char_wb 2-5) + multinomial Logistic Regression.
Fitted ONLY on train. Saves val + test class probabilities (columns = LABELS order) for blending."""
import os, time, joblib
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from common import load, time_split, full_train, normalize, seed_everything, OOF, SEED, LABELS, L2I, TARGET

C = 10.0


def fit_predict(train_df, pred_texts):
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=500_000)
    t = train_df.title.map(normalize)
    X = hstack([w.fit_transform(t), c.fit_transform(t)]).tocsr()
    y = train_df[TARGET].map(L2I).values
    m = LogisticRegression(C=C, max_iter=3000, random_state=SEED)
    m.fit(X, y)
    outs = []
    for texts in pred_texts:
        tt = pd.Series(texts).map(normalize)
        outs.append(m.predict_proba(hstack([w.transform(tt), c.transform(tt)]).tocsr()))
    return (w, c, m), outs


def save(df_ids, P, path, y=None):
    d = pd.DataFrame(P, columns=[f"p_{l}" for l in LABELS]); d.insert(0, "id", df_ids.values)
    if y is not None: d.insert(1, TARGET, y.values)
    d.to_csv(path, index=False)


if __name__ == "__main__":
    seed_everything(); os.makedirs(OOF, exist_ok=True); t0 = time.time()
    tr, te = load()
    a, b = time_split(tr)
    print(f"train part {len(a)} | val {len(b)}")
    _, (pv,) = fit_predict(a, [b.title])
    f = f1_score(b[TARGET].map(L2I), pv.argmax(1), average="macro")
    print(f"VAL macro-F1 (argmax) = {f:.4f}  ({time.time()-t0:.0f}s)")
    save(b.id, pv, f"{OOF}/val_tfidf.csv", b[TARGET])

    model, (pt,) = fit_predict(full_train(tr), [te.title])
    save(te.id, pt, f"{OOF}/test_tfidf.csv")
    joblib.dump(model, f"{OOF}/tfidf_lr.joblib")
    print(f"done in {time.time()-t0:.0f}s")
