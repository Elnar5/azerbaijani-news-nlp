"""Error analysis on the NOVEL validation group (max sim to train part < 0.6). Local only; no training, no test data.
Reads oof/val_xlmrl.csv, oof/val_svm.csv, oof/val_sim.csv; neighbours come from the time_split TRAIN PART only
(char_wb(3,5) TF-IDF fitted on the train part, same definition as common.max_sim_to_train).
Writes analysis/errors_novel.md. Usage: python 07_error_analysis.py [--n 15]"""
# EXPERIMENT (not used in the final submissions). Run from sentiment/: python experiments/07_error_analysis.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # sentiment/ (common.py)
import os, re, argparse
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from common import load, time_split, NOVEL_SIM, LABELS, L2I, TARGET, OOF, az_lower

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=15); args = ap.parse_args()
cols = [f"p_{l}" for l in LABELS]
tr, _ = load(); a, b = time_split(tr)
b = b.set_index("id")
sim = pd.read_csv(f"{OOF}/val_sim.csv").set_index("id").loc[b.index].sim
v = b[sim < NOVEL_SIM].copy()
for t in ["xlmrl", "svm"]:
    d = pd.read_csv(f"{OOF}/val_{t}.csv").set_index("id").loc[v.index]
    v[f"pred_{t}"] = np.array(LABELS)[d[cols].values.argmax(1)]
    v[f"conf_{t}"] = d[cols].values.max(1)
    v[f"err_{t}"] = v[f"pred_{t}"] != v[TARGET]
v["sim"] = sim.loc[v.index]
out = []
P = lambda *s: out.append(" ".join(str(x) for x in s))


def md(df, index=True, fmt="{:.3f}"):
    """Minimal markdown table (no tabulate dependency)."""
    d = df.reset_index() if index else df
    cell = lambda x: fmt.format(x) if isinstance(x, (float, np.floating)) else str(x)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(cell(x) for x in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)

# ---------- 1) confusion matrices ----------
P(f"# Error analysis — novel val titles (max sim < {NOVEL_SIM}): {len(v)}\n")
for t in ["xlmrl", "svm"]:
    cm = pd.DataFrame(confusion_matrix(v[TARGET], v[f"pred_{t}"], labels=LABELS),
                      index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS])
    P(f"## 1. Confusion matrix — {t} (novel macro F1 {f1_score(v[TARGET], v[f'pred_{t}'], average='macro'):.4f}, "
      f"error rate {v[f'err_{t}'].mean():.1%})\n"); P(md(cm)); P("")
both = (v.err_xlmrl & v.err_svm).mean(); P(f"Both wrong: {both:.1%} | only xlmrl wrong: {(v.err_xlmrl & ~v.err_svm).mean():.1%} | "
                                          f"only svm wrong: {(~v.err_xlmrl & v.err_svm).mean():.1%}\n")

# ---------- 2) feature groups ----------
CYR = re.compile(r"[А-Яа-яЁё]")
def feats(s):
    s = str(s); words = s.split()
    caps = [w for w in re.findall(r"[^\W\d_]{2,}", s) if w.upper() == w and w.lower() != w]
    return {
        "lang": "ru" if len(CYR.findall(s)) > 0.3 * max(1, len(re.findall(r"[^\W\d_]", s))) else "az",
        "len_words": "≤6" if len(words) <= 6 else "7-10" if len(words) <= 10 else "11-14" if len(words) <= 14 else "≥15",
        "caps_word": len(caps) > 0,
        "media_tag": bool(re.search(r"\b(video|foto|fotolar|fotosessiya|siyahı|açıqlama|yenilənib|видео|фото)\b", az_lower(s))),
        "question": "?" in s,
        "digits": bool(re.search(r"\d", s)),
        "quote": bool(re.search(r"[\"“”«»„]", s)),
        "exclamation": "!" in s,
    }
F = pd.DataFrame([feats(s) for s in v.title], index=v.index); v = v.join(F)
P("## 2. Error rate by feature group (novel)\n")
rows = []
for g in F.columns:
    for val_, m in v.groupby(g):
        rows.append({"feature": g, "value": val_, "n": len(m), "share": len(m) / len(v),
                     "err xlmrl": m.err_xlmrl.mean(), "Δ xlmrl": m.err_xlmrl.mean() - v.err_xlmrl.mean(),
                     "err svm": m.err_svm.mean(), "Δ svm": m.err_svm.mean() - v.err_svm.mean(),
                     "Pozitiv share": (m[TARGET] == "Pozitiv").mean(), "Neqativ share": (m[TARGET] == "Neqativ").mean()})
G = pd.DataFrame(rows)
P(f"Overall: err xlmrl {v.err_xlmrl.mean():.1%} | err svm {v.err_svm.mean():.1%}\n")
P(md(G, index=False)); P("")

# ---------- 3) examples per error type + 2 nearest train-part titles ----------
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
Xa = vec.fit_transform(a.title.astype(str)); Xv = vec.transform(v.title.astype(str))
P(f"## 3. Examples (xlmrl errors; {args.n} per type, most confident first) with the 2 nearest TRAIN-PART titles\n")
rng = np.random.default_rng(42)
for true_l in LABELS:
    for pred_l in LABELS:
        if true_l == pred_l: continue
        m = v[(v[TARGET] == true_l) & (v.pred_xlmrl == pred_l)].sort_values("conf_xlmrl", ascending=False)
        P(f"### true {true_l} → pred {pred_l}: {len(m)} errors ({len(m) / len(v):.1%} of novel)\n")
        for i, (idx, r) in enumerate(m.head(args.n).iterrows()):
            k = v.index.get_loc(idx); s = (Xv[k] @ Xa.T).toarray().ravel(); nn = np.argsort(-s)[:2]
            P(f"{i+1}. **{r.title}** — xlmrl {r.pred_xlmrl} ({r.conf_xlmrl:.2f}), svm {r.pred_svm}")
            for j in nn: P(f"   - nn {s[j]:.2f}: {a.title.iloc[j]} → *{a[TARGET].iloc[j]}*")
        P("")

os.makedirs("analysis", exist_ok=True)
open("analysis/errors_novel.md", "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out[:out.index(next(x for x in out if x.startswith('## 3.')))]))
print("full report: analysis/errors_novel.md")
