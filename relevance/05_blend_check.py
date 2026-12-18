"""Is a blend change real or noise? Split-half check on the NOVEL val rows (val only, no test data).

Blends are given as tags joined by '+'. The first blend is the reference. For every blend the same search as
03_blend.py (weights on the 0.05 simplex, threshold 0.20-0.70, max novel macro F1, same tie-breaking) is run on
one half of the novel val rows and scored on the other half. This is repeated over --reps stratified random
splits, both directions. Also reported: a paired bootstrap of the in-sample difference at the weights 03_blend.py
picks on all novel rows (this ignores the optimism of the weight search itself).
Usage: python 05_blend_check.py tfidf+svm+xlmrl tfidf+svm+xlmrl+mmb [--reps 20] [--boot 2000] [--seed 42]
"""
import argparse, itertools
import numpy as np, pandas as pd
from common import load, time_split, val_sim_cached, NOVEL_SIM, OOF, SEED

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("blends", nargs="+", help="blends as tag+tag+...; the first one is the reference")
ap.add_argument("--reps", type=int, default=20, help="random split-halves (each scored in both directions)")
ap.add_argument("--boot", type=int, default=2000, help="paired bootstrap resamples of the novel rows")
ap.add_argument("--seed", type=int, default=SEED)
args = ap.parse_args()
blends = [b.split("+") for b in args.blends]
tags = list(dict.fromkeys(t for b in blends for t in b))
TH = np.arange(0.2, 0.71, 0.01)                      # same grids as 03_blend.py
GRID = np.arange(0, 1.01, 0.05)
CHUNK = 256                                           # weight vectors per chunk (keeps RAM low)

tr, te = load(); a, b = time_split(tr)
val = b[["id", "relevant"]].copy()
for t in tags:
    v = pd.read_csv(f"{OOF}/val_{t}.csv")
    assert set(v.id) == set(val.id), f"val_{t}.csv ids differ from the current time_split (rerun {t})"
    val[t] = v.set_index("id").loc[val.id].p.values
    assert np.isfinite(val[t].values).all(), f"val_{t}.csv has non-finite probabilities"
nov = val_sim_cached(a, b) < NOVEL_SIM
y = val.relevant.values[nov].astype(bool)
P = {t: val[t].values[nov] for t in tags}
del tr, te, a, b, val
print(f"novel val rows: {len(y)} (positive {y.mean():.1%}) | blends: {', '.join(args.blends)}", flush=True)


def weights(k):
    """the 03_blend.py weight list, in its itertools.product order"""
    return [np.array(w) for w in itertools.product(GRID, repeat=k) if abs(sum(w) - 1) <= 1e-6]


def f1_from_counts(tp, fp, npos, nneg):
    """binary macro F1, same formula as common.f1_sweep"""
    fn, tn = npos - tp, nneg - fp
    with np.errstate(divide="ignore", invalid="ignore"):
        f1p = np.nan_to_num(2 * tp / (2 * tp + fp + fn)); f1n = np.nan_to_num(2 * tn / (2 * tn + fn + fp))
    return (f1p + f1n) / 2


def fit(blend, rows):
    """03_blend.py search on `rows`: the first (weight, threshold) with the max macro F1 -> (w, th, F1).
    Scores are built row-wise as Pb @ w, exactly like 03_blend.py's P[nov] @ w."""
    Pb = np.column_stack([P[t][rows] for t in blend]); yy = y[rows]
    Ppos, Pneg, npos, nneg = Pb[yy], Pb[~yy], yy.sum(), (~yy).sum()
    W = weights(len(blend)); F = np.empty((len(W), len(TH)))
    for c in range(0, len(W), CHUNK):
        Sp = np.column_stack([Ppos @ w for w in W[c: c + CHUNK]])
        Sn = np.column_stack([Pneg @ w for w in W[c: c + CHUNK]])
        for k, th in enumerate(TH):
            F[c: c + CHUNK, k] = f1_from_counts((Sp > th).sum(0), (Sn > th).sum(0), npos, nneg)
    i = int(np.argmax(F))                          # first max, weight-major: same tie-breaking as 03_blend.py
    wi, ti = divmod(i, len(TH))
    return W[wi], TH[ti], F[wi, ti]


def predict(blend, w, th, rows):
    return np.column_stack([P[t][rows] for t in blend]) @ w > th


def f1_rows(pred, rows):
    yy = y[rows]
    return float(f1_from_counts((pred & yy).sum(), (pred & ~yy).sum(), yy.sum(), (~yy).sum()))


# 1) in-sample: exactly what 03_blend.py picks on all novel rows
allr = np.arange(len(y))
ins = [fit(bl, allr) for bl in blends]
print("\nin-sample (selection on all novel rows, = 03_blend.py):")
for name, bl, (w, th, f) in zip(args.blends, blends, ins):
    print(f"  {name:40s} novel F1 {f:.4f} | weights {dict(zip(bl, np.round(w, 2).tolist()))} th={th:.2f}", flush=True)

# 2) split-half out-of-sample
rng = np.random.default_rng(args.seed)
pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
oos = np.zeros((2 * args.reps, len(blends)))
print(f"\nsplit-half (out-of-sample F1 per split, mean of both directions): {' | '.join(args.blends)}")
for r in range(args.reps):
    pp, nn = rng.permutation(pos), rng.permutation(neg)
    A = np.sort(np.r_[pp[: len(pp) // 2], nn[: len(nn) // 2]]); B = np.sort(np.r_[pp[len(pp) // 2:], nn[len(nn) // 2:]])
    for d, (fit_rows, test_rows) in enumerate(((A, B), (B, A))):
        for j, bl in enumerate(blends):
            w, th, _ = fit(bl, fit_rows)
            oos[2 * r + d, j] = f1_rows(predict(bl, w, th, test_rows), test_rows)
    print(f"  split {r + 1:2d}/{args.reps}: " + " | ".join(f"{x:.4f}" for x in oos[2 * r: 2 * r + 2].mean(0)), flush=True)

# 3) paired bootstrap of the in-sample difference (fixed in-sample weights and thresholds)
preds = [predict(bl, w, th, allr) for bl, (w, th, _) in zip(blends, ins)]
bf = np.zeros((args.boot, len(blends)))
for i in range(args.boot):
    idx = rng.integers(0, len(y), len(y))
    for j, p in enumerate(preds):
        bf[i, j] = f1_rows(p[idx], idx)

print(f"\ngain = blend - reference ({args.blends[0]}). out-of-sample: {2 * args.reps} halves (fit on one half of the "
      f"novel rows, score on the other). bootstrap: {args.boot} resamples of the in-sample predictions.")
print(f"  {'blend':40s} {'in-sample':>9s} {'oos mean':>9s} {'oos gain':>9s} {'sd':>7s} {'gain>0':>7s} | "
      f"{'boot gain 95% CI':>18s} {'P(>0)':>6s}")
for j, name in enumerate(args.blends):
    g = oos[:, j] - oos[:, 0]; d = bf[:, j] - bf[:, 0]
    lo, hi = np.percentile(d, [2.5, 97.5])
    extra = (f"{g.mean():+9.4f} {g.std(ddof=1):7.4f} {(g > 0).sum():3d}/{len(g):<3d} | [{lo:+.4f}, {hi:+.4f}] "
             f"{(d > 0).mean():6.2f}") if j else f"{'ref':>9s}"
    print(f"  {name:40s} {ins[j][2]:9.4f} {oos[:, j].mean():9.4f} {extra}")
