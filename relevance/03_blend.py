"""Blend model probabilities: weights + threshold tuned on the time-based validation set ONLY.
All choices use the NOVEL F1 = macro F1 on val titles whose max cosine similarity to the train part is < 0.6
(common.val_novel: char_wb 3-5 TF-IDF on normalize()d titles, fitted on the train part; train part + val only,
no test data or test statistics). Plain ("old") val F1 is inflated by near-duplicates and is only reported.
Usage: python 03_blend.py tfidf svm xlmrl [...]   (test file: test_<tag>_full.csv if present, else test_<tag>.csv)
"""
import sys, os, itertools
import numpy as np, pandas as pd
from common import load, time_split, val_sim_cached, f1_sweep, NOVEL_SIM, OOF, SUBS

if any(a in ("-h", "--help") for a in sys.argv[1:]):
    print(__doc__); raise SystemExit
tags = sys.argv[1:] or ["tfidf"]
TH = np.arange(0.2, 0.71, 0.01)

tr, te = load(); a, b = time_split(tr)
val = b[["id", "relevant"]].copy()
for t in tags:
    v = pd.read_csv(f"{OOF}/val_{t}.csv")
    assert set(v.id) == set(val.id), f"val_{t}.csv ids differ from the current time_split (rerun {t})"
    val[t] = v.set_index("id").loc[val.id].p.values
y = val.relevant.values; P = val[tags].values
sim = val_sim_cached(a, b); nov = sim < NOVEL_SIM
print(f"val rows: {len(val)} | novel (max sim < {NOVEL_SIM}): {nov.sum()} ({nov.mean():.1%})")
# similarity groups (reported only; all choices use NOVEL F1): new <0.6 | mid 0.6-0.8 | familiar >=0.8
GROUPS = {"new<0.6": nov, "mid": (sim >= NOVEL_SIM) & (sim < 0.8), "fam>=0.8": sim >= 0.8}
print("val titles per group: " + " | ".join(f"{g} {m.sum()} ({m.mean():.1%}, pos {y[m].mean():.1%})" for g, m in GROUPS.items()))


def groups(p, th):
    """macro F1 per similarity group at a fixed threshold"""
    return " | ".join(f"{g} {f1_sweep(y[m], p[m], [th])[0]:.4f}" for g, m in GROUPS.items())


def scores(p, th=None):
    """(novel F1, its th, old F1 at the same th, old F1 at its own best th)"""
    fn, fo = f1_sweep(y[nov], p[nov], TH), f1_sweep(y, p, TH)
    i = fn.argmax() if th is None else int(np.argmin(np.abs(TH - th)))
    return fn[i], TH[i], fo[i], fo.max(), TH[fo.argmax()]


print(f"  {'model':10s} {'novel F1':>8s} {'th':>5s} | {'old F1 @same th':>15s} | {'old F1 best':>11s} {'th':>5s}")
for t in tags:
    fn, th, fo_same, fo, tho = scores(val[t].values)
    print(f"  {t:10s} {fn:8.4f} {th:5.2f} | {fo_same:15.4f} | {fo:11.4f} {tho:5.2f}")
print("  groups @ each model's novel th:")
for t in tags:
    print(f"  {t:10s} {groups(val[t].values, scores(val[t].values)[1])}")

grid = np.arange(0, 1.01, 0.05)
best = (-1, None, None)
for w in itertools.product(grid, repeat=len(tags)):
    if abs(sum(w) - 1) > 1e-6: continue
    fn = f1_sweep(y[nov], P[nov] @ np.array(w), TH)
    if fn.max() > best[0]: best = (fn.max(), w, TH[fn.argmax()])
f_nov, w_best, th_best = best
fn, _, fo_same, fo, tho = scores(P @ np.array(w_best), th_best)
print(f"BLEND weights={dict(zip(tags, [float(x) for x in np.round(w_best, 2)]))} th={th_best:.2f} | "
      f"novel F1={fn:.4f} | old F1 @same th={fo_same:.4f} (old best {fo:.4f} @th={tho:.2f})")
print(f"  blend      {groups(P @ np.array(w_best), th_best)}")

sub = te[["id"]].copy(); pt = np.zeros(len(te))
for t, w in zip(tags, w_best):
    f = f"{OOF}/test_{t}_full.csv" if os.path.exists(f"{OOF}/test_{t}_full.csv") else f"{OOF}/test_{t}.csv"
    d = te[["id"]].merge(pd.read_csv(f), on="id", how="left"); assert d.p.notna().all(), f
    pt += w * d.p.values
sub["label"] = (pt > th_best).astype(int)

# submission format checks
ss = pd.read_csv(os.path.join(os.path.dirname(OOF), "data", "sample_submission_relevance.csv"))
assert list(sub.columns) == ["id", "label"] and len(sub) == len(ss) and set(sub.id) == set(ss.id) and sub.id.is_unique
assert set(sub.label.unique()) <= {0, 1}
os.makedirs(SUBS, exist_ok=True)
name = f"{SUBS}/sub_{'+'.join(tags)}_nov{f_nov:.4f}.csv"   # nov = novel F1
sub.to_csv(name, index=False)
print("saved", name, "| positive rate:", round(sub.label.mean(), 3))
