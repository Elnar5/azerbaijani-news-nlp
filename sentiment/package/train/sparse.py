"""TF-IDF models (CPU): word(1-2) + char_wb(2-5) TF-IDF on normalize()d titles, fitted on TRAIN ONLY.
  tfidf: multinomial LogisticRegression C=10
  svm:   LinearSVC C=3, probabilities via CalibratedClassifierCV(sigmoid, 5-fold on train)
Saved as a plain dict {kind, word, char, clf, labels} (no custom classes -> loads with sklearn only)."""
import joblib
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from common import normalize, LABELS, L2I, TARGET, SEED

SPARSE_MODELS = {
    "tfidf": lambda seed: LogisticRegression(C=10.0, max_iter=3000, random_state=seed),
    "svm": lambda seed: CalibratedClassifierCV(LinearSVC(C=3.0, max_iter=5000, random_state=seed), method="sigmoid", cv=5),
}


def train_sparse(name: str, train_df: pd.DataFrame, out_path: str, seed: int = SEED):
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=500_000)
    t = train_df.title.map(normalize)
    X = hstack([w.fit_transform(t), c.fit_transform(t)]).tocsr()
    clf = SPARSE_MODELS[name](seed)
    clf.fit(X, train_df[TARGET].map(L2I).values)
    joblib.dump({"kind": "tfidf_word_char", "word": w, "char": c, "clf": clf, "labels": LABELS}, out_path, compress=3)
    print(f"[{name}] features {X.shape} -> {out_path}")
