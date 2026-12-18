"""Build --extra-csv files (title,label,weight,folds) for cloud_train_student_kd_exp.py.
  para: external_data/paraphrases_filtered.csv -> exp/xlmrl_para_extra.csv
        label = majority label of the source title (ties dropped, same as dedup in training), weight 0.5,
        folds = every fold EXCEPT the source title's fold (a val title's paraphrases never enter that fold's train).
  pl:   exp/pl_probs.npz -> exp/xlmrl_pl_extra.csv
        for fold k: probabilities of fold model k (never trained on fold k) -> conf >= 0.97, top 10k per class, weight 0.3.
Both: rows equal to any sentiment-train title dropped; clean_external() removes rows overlapping test.csv.
Run from sentiment/:  python ../team/work/build_extra.py para|pl"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, "../team/work")
from common import clean_external
from cloud_train_student_kd import clean_text, CLASSES

W = "../team/work/exp"
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv")
sp = pd.read_csv("../team/work/splits/sentiment_neardup_folds.csv")
tr["t"] = tr.title.map(clean_text); tr["fold"] = sp.fold.values
train_titles = set(tr.t)
FOLDS = sorted(tr.fold.unique())


def finish(ext, path):
    n0 = len(ext)
    ext = ext[~ext.title.map(clean_text).isin(train_titles)]
    print(f"dropped {n0 - len(ext):,} rows equal to a train title")
    ext = clean_external(ext, te, col="title")
    ext.to_csv(path, index=False)
    print(f"saved {path}: {len(ext):,} rows | label shares {ext.label.value_counts(normalize=True).round(3).to_dict()}")


if sys.argv[1] == "para":
    p = pd.read_csv("external_data/paraphrases_filtered.csv")
    cnt = tr.groupby(["t", "sentiment"]).size().reset_index(name="c")
    top = cnt[cnt.c == cnt.groupby("t").c.transform("max")]
    top = top[~top.t.duplicated(keep=False)].set_index("t").sentiment      # ties dropped
    fold_of = tr.drop_duplicates("t").set_index("t").fold
    p["src"] = p.src_title.map(clean_text)
    p = p[p.src.isin(top.index)]
    ext = pd.DataFrame({"title": p.para, "label": p.src.map(top), "weight": 0.5,
                        "folds": p.src.map(fold_of).map(lambda f: " ".join(str(k) for k in FOLDS if k != f)),
                        "src_title": p.src})
    print(f"paraphrases {len(p):,} of {p.src.nunique():,} source titles")
    finish(ext, f"{W}/xlmrl_para_extra.csv")

elif sys.argv[1] == "pl":
    z = np.load(f"{W}/pl_probs.npz", allow_pickle=True); titles = z["titles"]
    s = z["soup"]
    parts = []
    for k in FOLDS:
        P = z[f"fold_{k}"]; conf = P.max(1); lab = P.argmax(1)
        print(f"fold {k}: argmax agreement with soup {(lab == s.argmax(1)).mean():.3f}")
        for c in range(3):
            idx = np.where((lab == c) & (conf >= 0.97))[0]
            idx = idx[np.argsort(-conf[idx], kind="stable")][:10_000]
            parts.append(pd.DataFrame({"title": titles[idx], "label": CLASSES[c], "weight": 0.3, "folds": str(k), "conf": conf[idx]}))
            print(f"   {CLASSES[c]}: {int(((lab == c) & (conf >= 0.97)).sum()):,} confident -> {len(idx):,}")
    finish(pd.concat(parts, ignore_index=True), f"{W}/xlmrl_pl_extra.csv")
