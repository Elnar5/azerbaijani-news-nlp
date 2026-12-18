"""Sentiment blend: model weights + per-class probability multipliers, tuned on time-based validation ONLY.
(Per-class multipliers are the 3-class equivalent of threshold tuning for Macro F1.)
All choices use the NOVEL F1: macro F1 on val titles whose max cosine similarity to the train part is < 0.6
(common.val_novel; computed from train part + val only, no test data/statistics). Plain val F1 is inflated by
near-duplicates and is only reported.

Usage: python 03_blend.py tfidf svm xlmrl [--calibrate] [--blend prob|logprob] [--t_fit novel|all]
  --calibrate      temperature scaling of every TRANSFORMER model: p_T = softmax(log p / T), T chosen by minimizing
                   val log-loss (rows: --t_fit, default novel). T is fitted on val only and applied unchanged to test.
  --blend logprob  geometric blend: softmax(sum_i w_i log p_i) instead of sum_i w_i p_i.
"""
import os, itertools, argparse, json
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, log_loss
from common import load, time_split, val_novel, NOVEL_SIM, OOF, SUBS, LABELS, L2I, TARGET

ap = argparse.ArgumentParser()
ap.add_argument("tags", nargs="*", default=["tfidf"])
ap.add_argument("--calibrate", action="store_true")
ap.add_argument("--blend", choices=["prob", "logprob"], default="prob")
ap.add_argument("--t_fit", choices=["novel", "all"], default="novel")
args = ap.parse_args()
tags = args.tags
SPARSE = {"tfidf": "tfidf_lr.joblib", "svm": "svm.joblib", "lrtune": None, "nbsvm": None}   # non-transformer tags
EPS = 1e-12

cols = [f"p_{l}" for l in LABELS]
val = {t: pd.read_csv(f"{OOF}/val_{t}.csv") for t in tags}
ids = val[tags[0]].id
for t in tags: val[t] = val[t].set_index("id").loc[ids]
y = val[tags[0]][TARGET].map(L2I).values
Pv = {t: val[t][cols].values for t in tags}

# novelty mask (train part + val only; cached)
spath = f"{OOF}/val_sim.csv"
if not (os.path.exists(spath) and set(pd.read_csv(spath).id) >= set(ids)):
    tr_, _ = load(); a, b = time_split(tr_); _, sim = val_novel(a, b)
    pd.DataFrame({"id": b.id, "sim": sim}).to_csv(spath, index=False)
sim = pd.read_csv(spath).set_index("id").loc[ids].sim.values
nov = sim < NOVEL_SIM
# similarity groups (reported only; choices use NOVEL F1): new <0.6 | mid 0.6-0.8 | familiar >=0.8
GROUPS = {"new<0.6": nov, "mid": (sim >= NOVEL_SIM) & (sim < 0.8), "fam>=0.8": sim >= 0.8}
print("val titles per group: " + " | ".join(f"{g} {m.sum()} ({m.mean():.1%})" for g, m in GROUPS.items()))

f1_raw = lambda P: f1_score(y, P.argmax(1), average="macro")
f1 = lambda P: f1_score(y[nov], P[nov].argmax(1), average="macro")   # NOVEL F1 (used for all choices)
f1_grp = lambda P, m: f1_score(y[m], P[m].argmax(1), average="macro")
report = lambda P: (f"novel {f1(P):.4f} | mid {f1_grp(P, GROUPS['mid']):.4f} | fam {f1_grp(P, GROUPS['fam>=0.8']):.4f}"
                    f" | old (all val) {f1_raw(P):.4f}")


def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def temp(P, T): return softmax(np.log(np.clip(P, EPS, 1)) / T)
def ll(P, m):
    Q = np.clip(P[m], EPS, 1); return log_loss(y[m], Q / Q.sum(1, keepdims=True), labels=[0, 1, 2])


# 0) temperature scaling (val only)
T = {t: 1.0 for t in tags}
if args.calibrate:
    fit_rows = nov if args.t_fit == "novel" else np.ones(len(y), bool)
    print(f"temperature scaling (log-loss on {args.t_fit} val rows; transformers only):")
    for t in tags:
        if t in SPARSE: continue
        r = minimize_scalar(lambda lt: ll(temp(Pv[t], np.exp(lt)), fit_rows), bounds=(np.log(0.2), np.log(20)), method="bounded")
        T[t] = float(np.exp(r.x))
        r_all = minimize_scalar(lambda lt: ll(temp(Pv[t], np.exp(lt)), np.ones(len(y), bool)), bounds=(np.log(0.2), np.log(20)), method="bounded")
        Pc = temp(Pv[t], T[t])
        print(f"  {t:10s} T={T[t]:.3f} (T fitted on all val would be {np.exp(r_all.x):.3f}) | log-loss novel "
              f"{ll(Pv[t], nov):.4f} -> {ll(Pc, nov):.4f} | all {ll(Pv[t], np.ones(len(y), bool)):.4f} -> "
              f"{ll(Pc, np.ones(len(y), bool)):.4f} | mean max-prob novel {Pv[t][nov].max(1).mean():.3f} -> {Pc[nov].max(1).mean():.3f}")
        Pv[t] = Pc
for t in tags: print(f"  {t:10s} {report(Pv[t])}")


def combine(Ps, w):
    if args.blend == "prob":
        return sum(wi * P for wi, P in zip(w, Ps))
    return softmax(sum(wi * np.log(np.clip(P, EPS, 1)) for wi, P in zip(w, Ps)))


# 1) model weights
best_w, best_f = None, -1
for w in itertools.product(np.arange(0, 1.01, 0.05), repeat=len(tags)):
    if abs(sum(w) - 1) > 1e-6: continue
    f = f1(combine([Pv[t] for t in tags], w))
    if f > best_f: best_f, best_w = f, w
Pb = combine([Pv[t] for t in tags], best_w)
# 2) per-class multipliers (Neytral fixed at 1)
grid = np.arange(0.6, 1.81, 0.05); best_m, best_fm = np.ones(3), best_f
for mn in grid:
    for mp in grid:
        m = np.array([mn, 1.0, mp]); f = f1(Pb * m)
        if f > best_fm + 1e-4: best_fm, best_m = f, m          # require real gain (val set is small)
mode = f"blend={args.blend}" + (f", calibrated (T fit: {args.t_fit})" if args.calibrate else "")
print(f"BLEND [{mode}] weights={dict(zip(tags, [float(x) for x in np.round(best_w, 2)]))} novel F1={best_f:.4f} | "
      f"+class multipliers {np.round(best_m, 2)} novel F1={best_fm:.4f}")
print(f"  blend      {report(Pb)}\n  blend+mult {report(Pb * best_m)}")

# test: same T, weights, multipliers (nothing fitted on test)
tr, te = load(); Pts = []; test_files = {}
for t in tags:
    f = f"{OOF}/test_{t}_full.csv" if os.path.exists(f"{OOF}/test_{t}_full.csv") else f"{OOF}/test_{t}.csv"
    test_files[t] = os.path.basename(f)
    d = te[["id"]].merge(pd.read_csv(f), on="id", how="left"); assert d[cols].notna().all().all(), f
    Pts.append(temp(d[cols].values, T[t]) if T[t] != 1.0 else d[cols].values)
Pt = combine(Pts, best_w)
sub = te[["id"]].copy(); sub["label"] = np.array(LABELS)[(Pt * best_m).argmax(1)]

ss = pd.read_csv(os.path.join(os.path.dirname(OOF), "data", "sample_submission_sentiment.csv"))
assert list(sub.columns) == ["id", "label"] and len(sub) == len(ss) and set(sub.id) == set(ss.id) and sub.id.is_unique
assert set(sub.label) <= set(LABELS)
os.makedirs(SUBS, exist_ok=True)
print("test files: " + ", ".join(f"{t} <- {f}" for t, f in test_files.items()))
full_used = any(f.endswith("_full.csv") for t, f in test_files.items() if t not in SPARSE)   # transformer refit on all train
suffix = ("_cal" if args.calibrate else "") + ("_log" if args.blend == "logprob" else "") + ("_full" if full_used else "")
name = f"{SUBS}/sub_{'+'.join(tags)}{suffix}_nov{best_fm:.4f}.csv"   # nov = novel F1
sub.to_csv(name, index=False)

# blend_config.json for solution/sentiment/model/ (inference/predict.py reads it)
cfg = {"labels": LABELS, "blend": args.blend, "test_files": test_files,
       "models": [({"name": t, "type": "sklearn_tfidf", "path": SPARSE[t]} if t in SPARSE else
                   {"name": t, "type": "transformer", "path": f"{t}_full", "max_len": 64, "batch_size": 64})
                  | {"weight": round(float(w), 4), "temperature": round(T[t], 4)} for t, w in zip(tags, best_w)],
       "multipliers": [round(float(x), 4) for x in best_m],
       "selected_by": {"metric": "novel macro F1 (val titles with max sim < 0.6)", "novel_f1": round(best_fm, 4),
                       "old_f1": round(f1_raw(Pb * best_m), 4),
                       "command": "python 03_blend.py " + " ".join(tags) + (" --calibrate" if args.calibrate else "")
                                  + (f" --blend {args.blend}" if args.blend != "prob" else "")
                                  + (f" --t_fit {args.t_fit}" if args.t_fit != "novel" else "")}}
json.dump(cfg, open(name.replace(".csv", ".blend_config.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("saved", name, "|", sub.label.value_counts(normalize=True).round(3).to_dict())
