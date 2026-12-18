"""Post-processing (run from sentiment/). Nothing is fitted on test.
  python 12_post_bgem3_allma.py full <tag>   -> subs/sub_<tag>.csv = argmax of outputs/<tag>/full/test_logits.npy (no bias)
  python 12_post_bgem3_allma.py oof          -> allma_kd5 vs bgem3_rdrop_kd5 OOF (+ Cyrillic F1), blend weight chosen on OOF only
  python 12_post_bgem3_allma.py blend <w>    -> w*softmax(allma_full) + (1-w)*softmax(bgem3 soup) -> subs/sub_bgem3+allma.csv"""
import json, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

LABELS = np.array(["Neqativ", "Neytral", "Pozitiv"]); L2I = {l: i for i, l in enumerate(LABELS)}
A = "../team/work/arena/sentiment"
te = pd.read_csv("data/test.csv")


def sm(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def cyr(s):
    letters = [c for c in str(s) if c.isalpha()]
    return sum("\u0400" <= c <= "\u04FF" for c in letters) / max(1, len(letters)) > 0.5


def mf1(y, p): return f1_score(y, p, average="macro")


cmd = sys.argv[1]
if cmd == "full":
    tag = sys.argv[2]; lg = np.load(f"{A}/{tag}/full/test_logits.npy"); assert lg.shape == (len(te), 3)
    out = f"subs/sub_{tag}.csv"; pd.DataFrame({"id": te.id, "label": LABELS[lg.argmax(1)]}).to_csv(out, index=False)
    print(f"{out} | shares {pd.Series(LABELS[lg.argmax(1)]).value_counts(normalize=True).round(3).to_dict()}")

elif cmd == "oof":
    tr = pd.read_csv("data/train.csv"); y = tr.sentiment.map(L2I).values
    folds = pd.read_csv("../team/work/splits/sentiment_neardup_folds.csv").fold.values; ru = tr.title.map(cyr).values
    Pa = sm(np.load(f"{A}/allma_kd5/oof_logits.npy").astype(float)); Pb = sm(np.load(f"{A}/bgem3_rdrop_kd5/oof_logits.npy").astype(float))
    for n, P in [("allma", Pa), ("bgem3", Pb)]:
        p = P.argmax(1)
        print(f"{n:6s} OOF F1 {mf1(y, p):.4f} | Cyrillic ({ru.sum():,} rows) {mf1(y[ru], p[ru]):.4f} | Latin {mf1(y[~ru], p[~ru]):.4f} | folds " +
              " ".join(f"{mf1(y[folds == f], p[folds == f]):.4f}" for f in range(5)))
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    sc = {w: mf1(y, (w * Pa + (1 - w) * Pb).argmax(1)) for w in grid}
    w = max(sc, key=sc.get); p = (w * Pa + (1 - w) * Pb).argmax(1); base = mf1(y, Pb.argmax(1))
    # nested check: weight picked on 4 folds, scored on the 5th
    pn = np.zeros_like(y)
    for f in range(5):
        t = folds != f; wf = max(grid, key=lambda g: mf1(y[t], (g * Pa[t] + (1 - g) * Pb[t]).argmax(1)))
        pn[folds == f] = (wf * Pa[folds == f] + (1 - wf) * Pb[folds == f]).argmax(1)
    print(f"blend w_allma={w}: OOF F1 {sc[w]:.4f} (+{sc[w] - base:.4f} vs bgem3 {base:.4f}) | nested {mf1(y, pn):.4f} (+{mf1(y, pn) - base:.4f}) | "
          f"Cyrillic {mf1(y[ru], p[ru]):.4f} | fold deltas " +
          " ".join(f"{mf1(y[folds == f], p[folds == f]) - mf1(y[folds == f], Pb.argmax(1)[folds == f]):+.4f}" for f in range(5)))
    json.dump({"w_allma": float(w), "oof_f1": sc[w], "bgem3_oof_f1": base, "nested_f1": mf1(y, pn)}, open(f"{A}/allma_blend.json", "w"), indent=2)

elif cmd == "blend":
    w = float(sys.argv[2])
    Pa = sm(np.load(f"{A}/allma_full/full/test_logits.npy").astype(float)); Pb = sm(np.load(f"{A}/bgem3_rdrop_kd5/soup/test_logits.npy").astype(float))
    out = "subs/sub_bgem3+allma.csv"
    pd.DataFrame({"id": te.id, "label": LABELS[(w * Pa + (1 - w) * Pb).argmax(1)]}).to_csv(out, index=False); print(out)
