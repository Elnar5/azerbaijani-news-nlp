"""
Auto Ensemble Optimizer + KD Teacher OOF Exporter (4th Laptop)
Handles:
  1. Full 5-fold OOF (99,232 for sentiment / 356,779 for relevance) OR Fold-0-only (--fold 0 with val_ids.npy)
  2. Strict <= 980,000,000 parameter budget (20M safety buffer under the 1B limit)
     OR unlimited-param mode (--unlimited-teacher) for Knowledge Distillation teacher OOF export!
  3. Z-score standardization per model (mu/sd computed strictly on validation/OOF, NEVER test!)
  4. Random Dirichlet + Nelder-Mead weight optimization + nested-CV Macro F1 bias/threshold tuning
  5. Automatically writes:
       - submissions/<track>_<tag>.csv
       - ensemble_config.json (ready for solution/<track>/inference/predict_ensemble.py!)
       - Optional --export-teacher-oof <path.npy> (aligned to full train.csv for KD!)

Usage example (manifest JSON):
  [
    {
      "name": "Qwen/Qwen3-Embedding-0.6B (soup 5-fold)",
      "subdir": "qwen3_emb_06b_soup",
      "params": 595776512,
      "val_logits": "work/arena/sentiment/qwen3_oof.npy",
      "test_logits": "work/arena/sentiment/qwen3_test.npy",
      "val_ids": null
    },
    {
      "name": "jhu-clsp/mmBERT-base (soup 5-fold)",
      "subdir": "mmbert_base_soup",
      "params": 307000000,
      "val_logits": "work/arena/sentiment/mmbert_oof.npy",
      "test_logits": "work/arena/sentiment/mmbert_test.npy",
      "val_ids": null
    }
  ]

  python work/auto_ensemble.py --track sentiment --manifest work/sent_manifest.json --tag final_le980m --write-config solution/sentiment/model/ensemble_config.json
  python work/auto_ensemble.py --track sentiment --manifest work/sent_manifest.json --unlimited-teacher --export-teacher-oof work/preds/sentiment_teacher_oof.npy
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["Neqativ", "Neytral", "Pozitiv"]
C2I = {c: i for i, c in enumerate(CLASSES)}


def f1_bin(yt, yp):
    cm = np.bincount(yt * 2 + yp, minlength=4).reshape(2, 2)
    tp0, fn0, fp0, tp1 = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    f0 = 2 * tp0 / (2 * tp0 + fp0 + fn0) if 2 * tp0 + fp0 + fn0 else 0.0
    f1 = 2 * tp1 / (2 * tp1 + fp0 + fn0) if 2 * tp1 + fp0 + fn0 else 0.0
    return 0.5 * (f0 + f1)


def f1_3(yt, yp):
    cm = np.bincount(yt * 3 + yp, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float)
    den = cm.sum(1) + cm.sum(0)
    return float(np.where(den > 0, 2 * tp / den, 0.0).mean())


def opt_bias_3(yt, lg, fast=False):
    n_grid = 17 if fast else 29
    bb, bf = (0.0, 0.0), -1.0
    for b1 in np.linspace(-1.2, 1.2, n_grid):
        for b2 in np.linspace(-1.2, 1.2, n_grid):
            s = f1_3(yt, np.argmax(lg + np.array([0.0, b1, b2]), 1))
            if s > bf:
                bf, bb = s, (float(b1), float(b2))
    if not fast:
        res = minimize(lambda p: -f1_3(yt, np.argmax(lg + np.array([0.0, p[0], p[1]]), 1)),
                       np.array(bb), method="Nelder-Mead", options={"maxiter": 100})
        if -res.fun > bf:
            bf, bb = float(-res.fun), (float(res.x[0]), float(res.x[1]))
    return [0.0, bb[0], bb[1]], bf


def opt_thresh_bin(yt, lg):
    pr = 1.0 / (1.0 + np.exp(-np.clip(lg, -40, 40)))
    bt, bf = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 161):
        s = f1_bin(yt, (pr >= t).astype(np.int64))
        if s > bf:
            bf, bt = s, float(t)
    return bt, bf


def score_raw(is_sent, yt, lg):
    if is_sent:
        return f1_3(yt, np.argmax(lg, 1))
    return f1_bin(yt, (lg >= 0.0).astype(np.int64))


def nested_eval(is_sent, yt, lg, folds):
    if folds is None or len(np.unique(folds)) < 2:
        if is_sent:
            bp, sf = opt_bias_3(yt, lg)
            return sf, bp
        bt, sf = opt_thresh_bin(yt, lg)
        return sf, bt

    uf = np.unique(folds)
    preds = np.zeros_like(yt)
    params = []
    for f in uf:
        tr, va = folds != f, folds == f
        if is_sent:
            bp, _ = opt_bias_3(yt[tr], lg[tr], fast=True)
            params.append(bp)
            preds[va] = np.argmax(lg[va] + np.asarray(bp), 1)
        else:
            bt, _ = opt_thresh_bin(yt[tr], lg[tr])
            params.append(bt)
            pr = 1.0 / (1.0 + np.exp(-np.clip(lg[va], -40, 40)))
            preds[va] = (pr >= bt).astype(np.int64)
    if is_sent:
        med_b = np.median(np.asarray(params), axis=0).tolist()
        return f1_3(yt, preds), [float(x) for x in med_b]
    return f1_bin(yt, preds), float(np.median(params))


def search_weights(is_sent, yt, vls, n_trials=400, seed=42):
    k = len(vls)
    if k == 1:
        return np.array([1.0]), score_raw(is_sent, yt, vls[0])
    rng = np.random.default_rng(seed)
    cands = [np.ones(k) / k]
    for i in range(k):
        e = np.zeros(k); e[i] = 1.0; cands.append(e)
    for _ in range(n_trials):
        cands.append(rng.dirichlet(np.ones(k) * 1.2))
    best_w, best_s = None, -1.0
    for w in cands:
        vb = sum(float(wi) * v for wi, v in zip(w, vls))
        s = score_raw(is_sent, yt, vb)
        if s > best_s:
            best_s, best_w = s, w
    return best_w / best_w.sum(), best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["sentiment", "relevance"], required=True)
    ap.add_argument("--manifest", type=Path, required=True, help="JSON list of model entries")
    ap.add_argument("--max-params", type=int, default=980_000_000)
    ap.add_argument("--max-k", type=int, default=4, help="Max models in an ensemble subset")
    ap.add_argument("--unlimited-teacher", action="store_true", help="Ignore param cap (for KD teacher OOF ONLY!)")
    ap.add_argument("--export-teacher-oof", type=Path, default=None, help="Save full-train teacher OOF .npy")
    ap.add_argument("--write-config", type=Path, default=None, help="Write ensemble_config.json")
    ap.add_argument("--tag", type=str, default="auto_ens")
    ap.add_argument("--trials", type=int, default=500)
    args = ap.parse_args()

    is_sent = args.track == "sentiment"
    df_tr = pd.read_csv(ROOT / "data" / f"{args.track}_train.csv")
    df_te = pd.read_csv(ROOT / "data" / "test.csv")
    y_all = (df_tr["sentiment"].map(C2I) if is_sent else df_tr["relevant"]).to_numpy(np.int64)
    sp = pd.read_csv(ROOT / "work" / "splits" / f"{args.track}_neardup_folds.csv")[["id", "fold"]]
    folds_all = df_tr[["id"]].merge(sp, on="id", how="left")["fold"].to_numpy(np.int64)
    id_to_row = {int(i): r for r, i in enumerate(df_tr["id"].to_numpy())}

    entries = json.loads(args.manifest.read_text(encoding="utf-8"))
    # Determine common evaluation rows (full OOF or shared val_ids intersection)
    common_rows = None
    loaded = []
    for e in entries:
        vp = Path(e["val_logits"])
        tp = Path(e["test_logits"])
        if not vp.is_absolute():
            vp = ROOT / vp
        if not tp.is_absolute():
            tp = ROOT / tp
        vl = np.load(vp).astype(np.float64)
        tl = np.load(tp).astype(np.float64)
        if e.get("val_ids"):
            vip = Path(e["val_ids"])
            if not vip.is_absolute():
                vip = ROOT / vip
            vids = np.load(vip)
            rows = np.array([id_to_row[int(i)] for i in vids], dtype=np.int64)
        else:
            assert len(vl) == len(df_tr), f"{e['name']}: expected {len(df_tr)} rows or provide val_ids"
            rows = np.arange(len(df_tr), dtype=np.int64)
        rset = set(rows.tolist())
        common_rows = rset if common_rows is None else (common_rows & rset)
        loaded.append({"entry": e, "vl": vl, "tl": tl, "row_map": {int(r): i for i, r in enumerate(rows)}})

    eval_rows = np.array(sorted(common_rows), dtype=np.int64)
    y_ev = y_all[eval_rows]
    f_ev = folds_all[eval_rows]
    print(f"=== {args.track.upper()} AUTO ENSEMBLE | models={len(loaded)} | eval_rows={len(eval_rows):,} | unique_folds={len(np.unique(f_ev))} ===")

    models = []
    for item in loaded:
        e = item["entry"]
        idx = np.array([item["row_map"][int(r)] for r in eval_rows], dtype=np.int64)
        vl = item["vl"][idx]
        tl = item["tl"]
        mu = float(vl.mean())
        sd = float(vl.std()) + 1e-8
        vl_s = (vl - mu) / sd
        tl_s = (tl - mu) / sd
        rf = score_raw(is_sent, y_ev, vl_s)
        nf, _ = nested_eval(is_sent, y_ev, vl_s, f_ev)
        print(f"  - {e['name']:44s} | params={e['params']/1e6:6.1f}M | raw={rf:.5f} | nested={nf:.5f}")
        models.append({"entry": e, "vl_s": vl_s, "tl_s": tl_s, "mu": mu, "sd": sd, "nested": nf})

    cap = 10**15 if args.unlimited_teacher else args.max_params
    max_k = len(models) if args.unlimited_teacher else min(args.max_k, len(models))

    best = None
    for k in range(1, max_k + 1):
        for comb in combinations(range(len(models)), k):
            tot_p = sum(models[i]["entry"]["params"] for i in comb)
            if tot_p > cap:
                continue
            vls = [models[i]["vl_s"] for i in comb]
            w, raw_s = search_weights(is_sent, y_ev, vls, n_trials=args.trials)
            vb = sum(float(wi) * v for wi, v in zip(w, vls))
            nst_s, param = nested_eval(is_sent, y_ev, vb, f_ev)
            if best is None or nst_s > best["nested"]:
                best = {"comb": comb, "w": w, "raw": raw_s, "nested": nst_s, "param": param, "params": tot_p}

    assert best is not None, "No subset fits within --max-params!"
    mode = "UNLIMITED TEACHER (KD ONLY!)" if args.unlimited_teacher else f"<= {args.max_params/1e6:.0f}M"
    print(f"\n*** WINNER [{mode}] | params={best['params']:,} | raw={best['raw']:.5f} | nested_F1={best['nested']:.5f} ***")
    for idx, wi in zip(best["comb"], best["w"]):
        print(f"  w={wi:.4f} | {models[idx]['entry']['name']} ({models[idx]['entry']['params']/1e6:.1f}M)")
    print(f"  Tuned param ({'bias' if is_sent else 'threshold'}): {best['param']}")

    vb_win = sum(float(wi) * models[idx]["vl_s"] for idx, wi in zip(best["comb"], best["w"]))
    tb_win = sum(float(wi) * models[idx]["tl_s"] for idx, wi in zip(best["comb"], best["w"]))

    if args.export_teacher_oof is not None:
        if len(eval_rows) != len(df_tr):
            print(f"[WARN] Teacher OOF has only {len(eval_rows)}/{len(df_tr)} rows (not full 5-fold)! Saving anyway.")
        args.export_teacher_oof.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.export_teacher_oof, vb_win.astype(np.float32))
        print(f"[OK] Saved KD teacher OOF -> {args.export_teacher_oof}")

    if args.write_config is not None:
        if best["params"] > 1_000_000_000:
            raise RuntimeError("Refusing to write inference ensemble_config.json with > 1B params!")
        cfg = {
            "track": args.track,
            "classes": CLASSES,
            "total_params": int(best["params"]),
            "nested_macro_f1": round(float(best["nested"]), 6),
            "models": [
                {
                    "name": models[idx]["entry"]["name"],
                    "subdir": models[idx]["entry"]["subdir"],
                    "weight": round(float(wi), 6),
                    "mu": round(float(models[idx]["mu"]), 8),
                    "sd": round(float(models[idx]["sd"]), 8),
                    "params": int(models[idx]["entry"]["params"]),
                }
                for idx, wi in zip(best["comb"], best["w"])
            ],
            "bias": best["param"] if is_sent else [0.0, 0.0, 0.0],
            "threshold": 0.5 if is_sent else float(best["param"]),
        }
        args.write_config.parent.mkdir(parents=True, exist_ok=True)
        args.write_config.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] Wrote inference config -> {args.write_config}")

    if is_sent:
        preds = [CLASSES[i] for i in np.argmax(tb_win + np.asarray(best["param"], dtype=np.float64), 1)]
    else:
        pr = 1.0 / (1.0 + np.exp(-np.clip(tb_win, -40, 40)))
        preds = (pr >= float(best["param"])).astype(np.int32)
    sub_p = ROOT / "submissions" / f"{args.track}_{args.tag}.csv"
    pd.DataFrame({"id": df_te["id"], "label": preds}).to_csv(sub_p, index=False)
    print(f"[OK] Saved submission -> {sub_p}")


if __name__ == "__main__":
    main()
