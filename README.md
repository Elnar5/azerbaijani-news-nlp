# Azerbaijani News Headlines — Relevance & Sentiment Classification

Text classification of science & education news headlines, mostly in Azerbaijani (~95%) and partly in Russian (~5%).
Two tasks, both scored with **Macro F1**:

- **Relevance** — binary: is the headline relevant to science & education?
- **Sentiment** — 3 classes: Pozitiv / Neytral / Neqativ.

The repo has the training / blending code, the experiment log and what we learned.
**No data, predictions or model weights are included** (see [data/README.md](data/README.md)).

## Tasks

| | Task 1 — Relevance | Task 2 — Sentiment |
|---|---|---|
| Question | Is the headline relevant to science & education? | Pozitiv / Neytral / Neqativ |
| Train | 356,779 rows (~221k unique titles), 27.8% positive | 99,232 rows (~49.7k unique) = the relevant rows of task 1 |
| Test | 45,808 titles (same file for both tasks) | scored on the relevant rows only |
| Metric | Macro F1 | Macro F1 (3 classes) |

Design constraints:

- **≤ 1B parameters** for the whole inference pipeline of a task (every model of an ensemble counts;
  a weight-averaged "soup" counts once).
- **CPU-only inference**, ≤ 10 GB RAM, **offline** (no paid APIs, no network).
- Nothing is fitted on test (no TF-IDF on test, no pseudo-labels, no thresholds or statistics from test).
- Pretrained models must have a commercial-use license (MIT / Apache-2.0); external / synthetic data is cleaned of
  test titles.

## Pipeline

```mermaid
flowchart LR
    D[train.csv<br/>dedup + normalize] --> V{Validation}
    V -->|time split, last 20% by id<br/>scored on NOVEL titles| TS[time-split pipeline]
    V -->|near-dup cluster<br/>StratifiedGroupKFold, 5 folds| KF[5-fold pipeline]

    TS --> S1[TF-IDF word 1-2 + char_wb 2-5<br/>LogReg / calibrated LinearSVC]
    TS --> T1[XLM-R-large, bge-m3, e5-large,<br/>mmBERT-base, joint 4-class]
    KF --> T2[XLM-R-large, bge-m3 R-Drop,<br/>bge-reranker, mmBERT, bert-large-aze<br/>LLRD + label smoothing + KD]
    T2 --> SO[fold soup<br/>= 1 checkpoint]

    S1 --> B[Blend<br/>weights + threshold / class multipliers<br/>chosen on val only]
    T1 --> B
    SO --> AE[auto_ensemble<br/>z-score + Dirichlet / Nelder-Mead<br/>≤ 980M params]
    S1 --> AE
    B --> K[kNN override<br/>nearest train title, sim ≥ 0.80]
    AE --> K
    K --> SUB[submission.csv<br/>CPU inference]
```

## Key finding: validation was leaking

Our first sentiment blend scored **0.8915 on validation but 0.824 on the held-out test set**. Cause: ~49% of the
time-split val titles have a near-duplicate "twin" in the train part (char_wb 3–5 TF-IDF cosine ≥ 0.8). Models just
remember those. In test this share is much lower, because test comes from later days.

What we did about it:

1. **Novel F1.** Every time-split decision (model, hyperparameters, blend weights, thresholds) is made on the val
   titles whose max similarity to the train part is **< 0.6** (32% of sentiment val, 41% of relevance val).
   Old val F1 is only reported. Similarity is computed from the train part + val only; we tried weighting val by
   similarity shares measured on test, but dropped it because test statistics are not allowed.
2. **Near-duplicate cluster 5-fold** (`team/`). Near-duplicate titles are clustered and a cluster
   never crosses folds (StratifiedGroupKFold). Cross-fold twins fall from 49% to ~5%, so OOF F1 is a more honest
   estimate and we get 5× more validation data.
3. **Split-half checks.** On a ~2k-title novel set the noise is about ±0.005, so blend changes were also checked
   out-of-sample (weights chosen on one half, scored on the other) and by paired bootstrap.

## Models

| Model | Params | Where | Notes |
|---|---|---|---|
| TF-IDF (word 1-2 + char_wb 2-5) + LogReg / calibrated LinearSVC | 0.4–2.2M | both tasks | strong on familiar (near-duplicate) titles |
| FacebookAI/xlm-roberta-large | 560M | both | best single model on new titles |
| BAAI/bge-m3 (+ R-Drop, fold soup) | 568M | both | best sentiment single model on time split (0.7655 novel) |
| intfloat/multilingual-e5-large | 560M | both | bf16 NaN-gradient issue, fixed with `SkipNonFinite` |
| jhu-clsp/mmBERT-base | 307M | both | base size → fits next to one large model (≈870M) |
| BAAI/bge-reranker-v2-m3 | 568M | sentiment (team) | |
| allmalab/bert-large-aze | 369M | sentiment | weak on Cyrillic titles |
| Joint 4-class XLM-R | 560M | both | one model for both tasks |
| Knowledge distillation | — | team | teacher = ensemble OOF logits, student trained on soft targets |
| kNN override | — | sentiment | if the nearest train title has sim ≥ 0.80, copy its label |

All models are MIT or Apache-2.0 (see [relevance/MODELS.md](relevance/MODELS.md)). Training ran on Modal / Colab GPUs;
inference runs on CPU.

## Results

Full log with every run: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).
Internal scores are either **time-split novel F1** or **near-dup 5-fold OOF F1**; the two are not comparable with each other.

### Relevance

| Experiment | Internal score | Test |
|---|---|---|
| TF-IDF + LogReg | novel 0.7656 | |
| TF-IDF + LinearSVC (C=0.1) | novel 0.7727 | |
| xlm-roberta-large (lr 1e-5, bs 32, 2 ep) | novel 0.8154 | |
| xlm-roberta-large (lr 3e-5, bs 128, 3 ep, bf16) | novel 0.8138 | |
| joint 4-class XLM-R | novel 0.8113 | |
| multilingual-e5-large | novel 0.8112 | |
| bge-m3 | novel 0.8082 | |
| mmBERT-base (lr 8e-5) | novel 0.8051 | |
| blend tfidf + xlmrl (0.10 / 0.90) | novel 0.8160 | |
| blend xlmrl + mmBERT (0.70 / 0.30), ≈870M | **novel 0.8202** (split-half +0.0031, 17/20) | |
| Our time-split pipeline | | **0.81** |
| mmBERT + bge-reranker fold-soup pipeline (near-dup 5-fold, `team/`) | | **0.839** |

### Sentiment

| Experiment | Internal score | Test |
|---|---|---|
| TF-IDF + LogReg | novel 0.6992 | |
| TF-IDF + LinearSVC | novel 0.6992 | |
| NB-SVM, LogReg grid | old val 0.857 / 0.869 | not used |
| xlm-roberta-large | novel 0.7625 | |
| bge-m3 | novel 0.7655 | |
| multilingual-e5-large | novel 0.7528 | |
| joint 4-class XLM-R | novel 0.7544 | |
| DAPT (MLM) XLM-R | novel 0.7619 | no gain |
| blend tfidf + svm + xlmrl (80% split XLM-R), picked by **old** val F1 (0.8915) | novel 0.7733 | **0.824** |
| same blend, calibrated (T = 2.515), picked by novel F1, XLM-R refit on full train (`tfidf+svm+xlmrl_cal_full`) | novel 0.7746 | **≈0.847** |
| + mmBERT-base in blend | novel 0.7771 in-sample, −0.0020 out-of-sample | not used |
| 5-fold XLM-R-large (LLRD 0.92, LS 0.02) | OOF 0.8344 | |
| 5-fold bge-reranker-v2-m3 / mmBERT-base | OOF 0.8234 / 0.8107 | |
| auto_ensemble XLM-R + mmBERT + SVM (867M) | OOF nested 0.8430 | |
| + LLM paraphrases (E4) | OOF 0.8453 (+0.0109, 5/5 folds) | |
| auto_ensemble with paraphrase model | OOF nested 0.8510 | |
| 5-fold **soup** ensemble (XLM-R + mmBERT + SVM) | | 0.83276 |
| soup + paraphrase ensemble (`exp_le980m`) | | 0.83838 |
| full-train XLM-R + paraphrases + svm + tfidf, T = 1 | | 0.83816 (**−0.009** vs ≈0.847) |
| same, T = 2.51 | | 0.82528 |
| label cleaning E2 (leaky) / E2b (leak-free) | +0.0103 / +0.0020 | |
| augmentation E3 / pseudo-labels E5 | +0.0011 / +0.0004 | noise |
| **bge-m3 R-Drop 5-fold soup** (`bge_m3_rdrop_v1_soup5`) | OOF 0.8407 (approximate reproduction) | **0.84694** ✅ best |
| + allmalab/bert-large-aze (0.3) | OOF nested 0.8454 | |
| kNN override S = 0.80 (time split) | val 0.8829 → 0.8928, novel unchanged | no test gain |

## What worked / what didn't

**Worked**
- Measuring on **novel titles** (or near-dup cluster folds) instead of the plain split — it is what moved sentiment
  from 0.824 to ≈0.847.
- bge-m3 with R-Drop as a 5-fold soup: best sentiment test (0.84694).
- **One XLM-R trained on all data** beat the XLM-R + mmBERT 5-fold soup ensemble on the held-out test set (≈0.847 vs 0.83276).
- TF-IDF / SVM next to a transformer: they win on familiar titles, the transformer wins on new ones.
- A base model (mmBERT) next to one large model to use the 1B budget (relevance +0.003, consistent out-of-sample).
- Skipping non-finite gradient steps made bge-m3 / e5 trainable in bf16.
- The mmBERT + bge-reranker fold-soup pipeline on relevance (0.81 → 0.839).

**Didn't work**
- **Synthetic paraphrases**: +0.011 OOF, but the full-train paraphrase model scored 0.83816 vs ≈0.847 without them
  (−0.009). In the soup ensemble they added +0.0056 (0.83276 → 0.83838), still below the best submissions.
- kNN override (S = 0.80): +0.010 on time-split val, no gain on the test set.
- DAPT (masked-LM on the headlines), NB-SVM, LogReg grid search, augmentation, pseudo-labels, temperature /
  log-prob blending: all within noise.
- Two large models in one ensemble would have helped in-sample but break the 1B limit.

## Lessons

1. **Full data > fold soup ensemble.** One XLM-R trained on everything (≈0.847) beat the 5-fold soup ensemble (0.83276).
2. **Synthetic paraphrases did not help on the held-out test set**, even with a clear OOF gain (+0.011): the full-train
   paraphrase model lost 0.009 to the same model without them. They helped the model on the training distribution,
   not on new days.
3. **Deduplicate before you validate.** 135k duplicate relevance titles and ~49% near-duplicate val titles made the
   first validation useless. Dedup + novel F1 / cluster folds fixed the model selection.
4. **There is a label-inconsistency ceiling.** On 52.6% of XLM-R's sentiment errors the 5 nearest train titles agree
   with the model, not with the val label; near-identical titles carry different labels. Past a point, extra model
   capacity cannot fix that.
5. Check tiny gains out-of-sample: several +0.003 in-sample blend gains were negative on the held-out half.

## Repository layout

```
azerbaijani-news-nlp/
├── relevance/            time-split pipeline for task 1          → relevance/README.md
├── sentiment/            time-split pipeline for task 2          → sentiment/README.md
│   ├── experiments/      scripts we tried but did not use in the final submissions
│   ├── notebooks/        Colab notebooks (train / DAPT / joint)
│   └── package/          CPU-only, offline inference package (train/ + inference/)
├── team/                 5-fold pipeline: KD student trainer, teacher, auto_ensemble → team/README.md
├── docs/EXPERIMENTS.md   every experiment with scores
├── data/README.md        where to put the data (not included)
├── modal_run.py          run any training script on a Modal GPU
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/Elnar5/azerbaijani-news-nlp && cd azerbaijani-news-nlp
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put the data files in place: see data/README.md
```

**Relevance** (run inside `relevance/`):

```bash
python 01_tfidf.py                                         # TF-IDF + LogReg  -> oof/{val,test}_tfidf.csv
python 04_svm.py                                           # TF-IDF + LinearSVC
python 02_transformer.py --model xlm-roberta-large --tag xlmrl --epochs 2 --lr 1e-5 --bs 32      # GPU
python 02_transformer.py --model jhu-clsp/mmBERT-base --tag mmb_lr8 --epochs 3 --lr 8e-5 --bs 128 --bf16
python 03_blend.py tfidf svm xlmrl mmb_lr8                 # weights + threshold on novel F1 -> subs/
python 05_blend_check.py tfidf+svm+xlmrl tfidf+svm+xlmrl+mmb_lr8   # is the gain real?
```

**Sentiment** (run inside `sentiment/`):

```bash
python 01_tfidf.py && python 04_svm.py
python 02_transformer.py --model xlm-roberta-large --tag xlmrl --epochs 3 --lr 1e-5 --bs 32      # GPU
python 02_transformer.py --model xlm-roberta-large --tag xlmrl --epochs 3 --lr 1e-5 --bs 32 --full
python 03_blend.py tfidf svm xlmrl --calibrate             # the test set ≈0.847 blend
python 10_knn_timesplit.py val                             # choose S for the kNN override
# CPU-only inference package:
cd package && python train/train.py --data ./data/train.csv --seed 42
python inference/predict.py --model model/ --input data/test.csv --output submission.csv
```

**Team 5-fold pipeline**: see [team/README.md](team/README.md). **Cloud GPU**: `modal run modal_run.py::main
--script relevance/02_transformer.py --args="..."` (needs a Modal account; see the docstring).

## Team

Developed by a team of 3. Repository maintained by Elnar5 (github.com/Elnar5).

## License

MIT — see [LICENSE](LICENSE). Pretrained models keep their own licenses (MIT / Apache-2.0).
