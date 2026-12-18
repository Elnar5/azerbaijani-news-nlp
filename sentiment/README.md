# Sentiment (task 2)

3-class classification of science & education headlines: Pozitiv / Neytral / Neqativ. Metric: Macro F1.
60% of the total score. Run every command inside this folder; data goes to `sentiment/data/`
(see [../data/README.md](../data/README.md)).

## Time-split pipeline — test ≈0.847 (best overall: bge-m3 R-Drop soup5, test 0.84694)

```
TF-IDF + LogReg (C=10)          w 0.10 ─┐
TF-IDF + calibrated LinearSVC   w 0.20 ─┼─► Σ w·P ─► × class multipliers [1.05, 1, 0.8] ─► argmax
xlm-roberta-large, full train   w 0.70 ─┘   (XLM-R probabilities: softmax(logits / T), T = 2.515)
```

- XLM-R fine-tuned on **all** deduplicated train (`--full`); weights, T and multipliers chosen on the time-split
  **novel F1** (0.7746). Config: [package/model/blend_config_0847.json](package/model/blend_config_0847.json).
- ~563M parameters, CPU-only inference.
- History: first blend picked by plain val F1 (0.8915) → **test 0.824**; same models picked by novel F1, calibrated,
  XLM-R refit on full train → **test ≈0.847**.
- kNN override with S = 0.80 (`10_knn_timesplit.py`): val 0.8829 → 0.8928, changes ~0.2–0.3% of test labels, but no
  gain on the test set.

Best sentiment test overall: **0.84694**, bge-m3 with R-Drop as a 5-fold soup (`bge_m3_rdrop_v1_soup5`;
an approximate reproduction is `12_post_bgem3_allma.py` + `../team/`). Below ≈0.847 on the test set: the 5-fold soup ensemble
(0.83276), soup + paraphrases (0.83838), full-train XLM-R + paraphrases (0.83816 with T = 1, 0.82528 with T = 2.51).
The kNN override gave no test gain. Details: [../docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md#sentiment-3-classes-macro-f1).

## Parameters

| Tag | Model | Settings | Novel F1 |
|---|---|---|---|
| tfidf | TF-IDF word(1-2) + char_wb(2-5) + multinomial LogReg | C=10 | 0.6992 |
| svm | same features + LinearSVC | C=3, sigmoid calibration cv=5 | 0.6992 |
| xlmrl | xlm-roberta-large | lr 1e-5, bs 32, 3 ep, max_len 64, seed 42 | 0.7625 |
| bgem3 | BAAI/bge-m3 | lr 2e-5, bs 32, 5 ep, bf16 | 0.7655 |
| e5l | multilingual-e5-large | lr 2e-5, bs 32, 5 ep, bf16 | 0.7528 |
| joint | 4-class XLM-R (`05_joint.py`) | lr 3e-5, bs 128, 3 ep, bf16 | 0.7544 |

## Files

| File | What it does |
|---|---|
| `common.py`, `tfidf_common.py`, `train_utils.py` | shared helpers: time split, novel similarity, TF-IDF features, focal / label-smoothing trainer |
| `01_tfidf.py`, `04_svm.py` | sparse models → `oof/{val,test}_<tag>.csv` |
| `02_transformer.py` | fine-tune an encoder (XLM-R, bge-m3, e5, mmBERT); `--full`, `--predict_only` |
| `05_joint.py` | one 4-class model for both tasks (not relevant / Pozitiv / Neytral / Neqativ) |
| `03_blend.py` | weights + class multipliers on novel F1; `--calibrate` (temperature), `--blend logprob` |
| `08_team_sparse_oof.py` | sparse-model OOF logits on the near-dup folds, for `../team/work/auto_ensemble.py` |
| `10_knn_timesplit.py` | kNN override: choose S on val, apply to a submission |
| `11_blend_para_full.py` | fixed-weight blend of the full-train paraphrase model (test 0.83816 / 0.82528) |
| `12_post_bgem3_allma.py` | bge-m3 R-Drop soup + bert-large-aze blend (weight chosen on OOF) |
| `experiments/` | tried, not used: DAPT (MLM), NB-SVM, LogReg grid, error analysis, kNN override on folds |
| `notebooks/` | Colab runners (train, DAPT, joint) |
| `package/` | CPU-only offline package: `train/train.py` trains on full train, `inference/predict.py` predicts |

## Run

```bash
python 01_tfidf.py
python 04_svm.py
python 02_transformer.py --model xlm-roberta-large --tag xlmrl --epochs 3 --lr 1e-5 --bs 32          # val run
python 02_transformer.py --model xlm-roberta-large --tag xlmrl --epochs 3 --lr 1e-5 --bs 32 --full   # test preds
python 03_blend.py tfidf svm xlmrl --calibrate
python 10_knn_timesplit.py val                       # pick S
python 10_knn_timesplit.py apply 0.8 subs/<submission>.csv
```

Inference package (CPU only, offline; put `train.csv` / `test.csv` in `package/data/`):

```bash
cd package
pip install -r requirements.txt
cp model/blend_config_0847.json model/blend_config.json     # the test set ≈0.847 blend
python train/train.py --data ./data/train.csv --seed 42        # tfidf + svm on CPU, transformer needs a GPU
python inference/predict.py --model model/ --input data/test.csv --output submission.csv
```

The default `package/model/blend_config.json` is the TF-IDF + SVM-only variant (no GPU needed, ~1 min on CPU, peak RAM
0.55 GB).
