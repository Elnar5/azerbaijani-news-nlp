"""Fixed-weight probability blend (same form as the test-≈0.847 blend, 03_blend.py --blend prob):
   P = 0.70 * softmax(xlmrl_para_full logits / T) + 0.20 * svm + 0.10 * tfidf, argmax, no class multipliers/bias.
Nothing is fitted here; test is only predicted. tfidf/svm = oof/test_{tfidf,svm}.csv (full-train sparse models of the package).
Usage (from sentiment/): python 11_blend_para_full.py [T]   (default T=1)"""
import sys
import numpy as np, pandas as pd

LABELS = ["Neqativ", "Neytral", "Pozitiv"]
T = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
te = pd.read_csv("data/test.csv")
lg = np.load("../team/work/arena/sentiment/xlmrl_para_full/full/test_logits.npy").astype(np.float64)
assert lg.shape == (len(te), 3)
z = lg / T; z -= z.max(1, keepdims=True); p_tr = np.exp(z); p_tr /= p_tr.sum(1, keepdims=True)


def sparse(tag):
    d = pd.read_csv(f"oof/test_{tag}.csv")
    assert (d.id.values == te.id.values).all()
    return d[[f"p_{l}" for l in LABELS]].to_numpy()


P = 0.70 * p_tr + 0.20 * sparse("svm") + 0.10 * sparse("tfidf")
sub = pd.DataFrame({"id": te.id, "label": np.array(LABELS)[P.argmax(1)]})
assert len(sub) == 45808 and sub.label.isin(LABELS).all()
name = f"subs/sub_xlmrl_para_full+svm+tfidf_w70-20-10{'' if T == 1 else f'_T{T:g}'}.csv"
sub.to_csv(name, index=False)
print(f"{name} | label shares {sub.label.value_counts(normalize=True).round(3).to_dict()}")
print(f"agreement with transformer argmax alone: {(P.argmax(1) == lg.argmax(1)).mean():.4f}")
