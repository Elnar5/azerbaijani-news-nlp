# Relevance (task 1)

Binary classification: is a news headline relevant to science & education? Metric: Macro F1.
Run every command inside this folder. Data goes to `relevance/data/` (see [../data/README.md](../data/README.md)).

## Best pipeline (time split)

```
TF-IDF word(1-2) + char_wb(2-5) ─┐
TF-IDF + calibrated LinearSVC   ─┤
xlm-roberta-large (559.9M)      ─┼─► weighted probability blend ─► threshold ─► label
mmBERT-base (307.5M)            ─┘     weights + threshold chosen on NOVEL val F1
```

Best constraint-compliant blend: **xlmrl 0.70 + mmb_lr8 0.30, threshold 0.59** → novel F1 **0.8202** (old val F1 0.8586),
≈ 870M parameters. Split-half out-of-sample gain over `tfidf+svm+xlmrl`: +0.0031, positive in 17/20 splits.

Our time-split pipeline scored **0.81** on the held-out test set. The near-dup 5-fold + KD + soup pipeline
(`../team/`) scored **0.839** and was the stronger relevance submission.

## Validation

`common.time_split`: the last 20% of train by id is val (`VAL_QUANTILE = 0.80`); both parts deduplicated, val titles
seen in the train part removed → 187,530 train / 33,832 val.
**Novel F1** = Macro F1 on the 13,752 val titles (40.6%) whose max cosine similarity to the train part is < 0.6
(char_wb 3–5 TF-IDF, fitted on the train part only; cached in `oof/val_sim_q0.80.csv`). All choices use novel F1.

## Parameters

| Tag | Model | Settings | Novel F1 |
|---|---|---|---|
| tfidf | TF-IDF + LogReg | word(1-2) min_df 2 + char_wb(2-5) min_df 3, sublinear, C=8 | 0.7656 |
| svm | TF-IDF + LinearSVC | same features, C=0.1, sigmoid calibration cv=5 | 0.7727 |
| xlmrl | xlm-roberta-large | lr 1e-5, bs 32, 2 ep, max_len 64, warmup 6%, seed 42 | 0.8154 |
| xlmrl2 | xlm-roberta-large | lr 3e-5, bs 128, 3 ep, bf16 | 0.8138 |
| e5l | multilingual-e5-large | lr 3e-5, bs 128, 3 ep, bf16, NaN steps skipped | 0.8112 |
| bgem3 | BAAI/bge-m3 | lr 3e-5, bs 128, 3 ep, bf16, NaN steps skipped | 0.8082 |
| mmb_lr8 | jhu-clsp/mmBERT-base | lr 8e-5, bs 128, 3 ep, bf16 | 0.8051 |
| joint | 4-class XLM-R (`../sentiment/05_joint.py`) | lr 3e-5, bs 128, 3 ep, bf16 | 0.8113 |

Only one ~560M model fits in a blend (2 × large = 1.12B > 1B). Licenses: [MODELS.md](MODELS.md).
Full results: [../docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md#relevance-binary-macro-f1).

## Files

| File | What it does |
|---|---|
| `common.py` | seeding, text normalization, leak-free time split, novel-similarity cache, external-data cleaning |
| `01_tfidf.py` | TF-IDF + LogReg → `oof/{val,test}_tfidf.csv` |
| `04_svm.py` | TF-IDF + calibrated LinearSVC, C sweep on novel F1 |
| `02_transformer.py` | fine-tune any HF encoder; `--full` refit, `--predict_only --device cpu`; skips NaN-gradient steps |
| `03_blend.py` | weights + threshold on novel F1, per-similarity-group report → `subs/` |
| `05_blend_check.py` | split-half out-of-sample + paired bootstrap: is a blend gain real? |
| `notebooks/colab_train.ipynb` | Colab runner for `02_transformer.py` |

## Run

```bash
python 01_tfidf.py
python 04_svm.py                     # or: python 04_svm.py --C 0.1
python 02_transformer.py --model xlm-roberta-large --tag xlmrl --epochs 2 --lr 1e-5 --bs 32
python 02_transformer.py --model jhu-clsp/mmBERT-base --tag mmb_lr8 --epochs 3 --lr 8e-5 --bs 128 --bf16
python 03_blend.py tfidf svm xlmrl mmb_lr8
python 05_blend_check.py tfidf+svm+xlmrl tfidf+svm+xlmrl+mmb_lr8
# CPU inference from a saved checkpoint:
python 02_transformer.py --predict_only --ckpt ckpt/xlmrl_full --tag xlmrl_full --device cpu
```

GPU training on Modal: `modal run ../modal_run.py::main --script relevance/02_transformer.py --args="--model ... --bf16"`
(run from the repo root).
