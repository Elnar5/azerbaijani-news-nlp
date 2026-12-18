# Experiment log

Every experiment we ran for the two tasks, in chronological order. Merged from the per-task logs kept during the
project (2026-12-17 … 2026-12-18). Numbers are copied from those logs.

**Metrics used below**

| Name | Definition | Used for |
|---|---|---|
| Old val F1 | Macro F1 on the time-split validation (last 20% of train by id, dedup, titles seen in the train part removed) | reported only — inflated by near-duplicates |
| **Novel F1** | Macro F1 on the val titles whose max cosine similarity to the train part is < 0.6 (char_wb 3–5 TF-IDF fitted on the train part only) | every time-split decision |
| mid / fam | Macro F1 on val titles with similarity 0.6–0.8 / ≥ 0.8 | reported only |
| OOF raw / nested | Macro F1 of the 5-fold out-of-fold predictions on near-duplicate cluster folds; "nested" = bias/weights tuned out-of-fold | the team (5-fold) pipeline |
| Test | Held-out test set score | final check |

The time-split novel F1 and the 5-fold OOF F1 are different val sets and are **not directly comparable**.
Thresholds, weights and multipliers are always chosen on validation / OOF; no number measured on test is used anywhere.

---

## Relevance (binary, Macro F1)

### 2026-12-17 — first baselines (VAL_QUANTILE = 0.85, old metric)

| Model (tag) | Hyperparameters | Old val F1 | Threshold | Params |
|---|---|---|---|---|
| TF-IDF + LogReg (`tfidf`) | word(1-2) min_df 2 + char_wb(2-5) min_df 3, sublinear, C=8, liblinear | 0.8536 | 0.37 | 448,605 coefs |
| blend tfidf + xlmrl | 0.45 / 0.55 (scored on the 25,102 common val rows of both splits) | 0.8618 | 0.49 | ~560M + 0.45M |

### 2026-12-17 — validation switched to VAL_QUANTILE = 0.80, primary metric = novel F1

Train part 187,530, val 33,832. Novel val: 13,752 / 33,832 (40.6%), positive rate 12.5% vs 19.5% on all val.

| Model (tag) | Hyperparameters | Novel F1 (th) | Old val F1 | Params |
|---|---|---|---|---|
| TF-IDF + LogReg (`tfidf`) | as above | 0.7656 (0.35) | 0.8501 | 448,605 |
| TF-IDF + LinearSVC (`svm`) | same features, C=0.1, CalibratedClassifierCV sigmoid cv=5 | 0.7727 (0.32) | 0.8388 | 2,243,025 |
| xlm-roberta-large (`xlmrl`) | lr 1e-5, bs 32, 2 ep, max_len 64, warmup 6%, Colab, train part | 0.8154 (0.58) | 0.8527 | ~560M |
| blend tfidf + svm + xlmrl | 0.10 / 0.00 / 0.90 | **0.8160** (0.55) | 0.8541 | ~560M |

- SVM C sweep (novel / old): 0.1 → 0.7727 / 0.8388, 0.3 → 0.7715 / 0.8469, 0.8 → 0.7649 / 0.8500, 1.5 → 0.7573 / 0.8491.
  Novel F1 prefers strong regularization, old F1 the opposite.
- The blend gives svm weight 0.

### 2026-12-17 — xlmrl2 on Modal (H100, bf16, bs 128)

| Model / blend | Hyperparameters | Novel F1 (th) | Old F1 | Params |
|---|---|---|---|---|
| xlm-roberta-large (`xlmrl2`) | lr 3e-5, bs 128, 3 ep, bf16; 8.0 min | 0.8138 (0.55) | 0.8575 | ~560M |
| tfidf + svm + xlmrl2 | 0.10 / 0.10 / 0.80 | 0.8147 (0.52) | 0.8591 | ~563M |
| tfidf + svm + xlmrl + xlmrl2 | 0.00 / 0.20 / 0.50 / 0.30 | 0.8175 (0.52) | 0.8582 | **1.12B — not allowed** |

Per-epoch old F1: 0.8412 → 0.8532 → 0.8575. Better old F1 (+0.005) but slightly worse novel F1 (−0.0016) than xlmrl.

### 2026-12-17 — joint 4-class model (`sentiment/05_joint.py`, H200)

One xlm-roberta-large with classes {not relevant, Pozitiv, Neytral, Neqativ}; relevance p = P1+P2+P3.

| Model / blend | Novel F1 | mid | fam | Old F1 | Constraint |
|---|---|---|---|---|---|
| xlmrl | 0.8154 (0.58) | 0.8273 | 0.8788 | 0.8527 | ~560M |
| joint | 0.8113 (0.50) | 0.8281 | 0.8870 | 0.8558 | ~560M |
| tfidf 0.1 + svm 0.2 + xlmrl 0.5 + joint 0.2 | 0.8171 | 0.8333 | 0.8878 | 0.8592 | not allowed (2 × large) |
| tfidf 0 + svm 0.3 + joint 0.7 | 0.8136 | 0.8324 | 0.8898 | 0.8589 | ✅ ~563M |

### 2026-12-17 — bge-m3, multilingual-e5-large, xlmrl2 `--full` (H200)

- bge-m3 and e5-large at bf16 / bs 128 produced **non-finite gradients with a finite loss** on the same specific batches
  (steps 270, 369, 577, …) at both lr 3e-5 and 1e-5; xlm-roberta-large was fine on the same batches. bf16 has no
  GradScaler, so one such step turns all weights into NaN. Fix: a `SkipNonFinite` callback in `02_transformer.py` drops
  the gradients of those steps (like fp16 GradScaler) and stops after `--max_skips` (20).
- With the guard: e5l skipped 15/4,398 steps, bgem3 14.

| Model (tag) | Hyperparameters | Novel F1 (th) | mid | fam | Old F1 | Params |
|---|---|---|---|---|---|---|
| xlm-roberta-large (`xlmrl`) | Colab lr 1e-5 bs 32 2 ep | 0.8154 (0.58) | 0.8273 | 0.8788 | 0.8527 | ~560M |
| xlm-roberta-large (`xlmrl2`) | lr 3e-5 bs 128 3 ep bf16 | 0.8138 (0.55) | 0.8325 | 0.8873 | 0.8575 | ~560M |
| BAAI/bge-m3 (`bgem3`) | lr 3e-5 bs 128 3 ep bf16 | 0.8082 (0.54) | 0.8319 | 0.9007 | 0.8627 | ~568M |
| multilingual-e5-large (`e5l`) | lr 3e-5 bs 128 3 ep bf16 | 0.8112 (0.52) | 0.8276 | 0.8948 | 0.8597 | ~560M |

| Blend (one large model each) | Weights tfidf / svm / large | th | Novel F1 | Old F1 |
|---|---|---|---|---|
| tfidf + svm + xlmrl | 0.10 / 0.00 / 0.90 | 0.55 | **0.8160** | 0.8541 |
| tfidf + svm + xlmrl2 (test from `--full`) | 0.10 / 0.10 / 0.80 | 0.52 | 0.8147 | 0.8591 |
| tfidf + svm + bgem3 | 0.00 / 0.35 / 0.65 | 0.44 | 0.8116 | 0.8642 |
| tfidf + svm + e5l | 0.05 / 0.30 / 0.65 | 0.48 | 0.8115 | 0.8614 |

bge-m3 / e5 have the best old and fam F1 but lower novel F1: their gain comes from titles similar to train.

### 2026-12-18 — mmBERT-base (jhu-clsp/mmBERT-base, ~307.5M), lr sweep, bs 128, 3 ep, bf16

| Tag | lr | Novel F1 (th) | mid | fam | Old F1 |
|---|---|---|---|---|---|
| mmb_lr3 | 3e-5 | 0.7987 (0.38) | 0.8275 | 0.9081 | 0.8634 |
| mmb_lr5 | 5e-5 | 0.8036 (0.40) | 0.8273 | 0.9052 | 0.8634 |
| mmb_lr8 | 8e-5 | 0.8051 (0.54) | 0.8316 | 0.8865 | 0.8552 |

A base model fits next to one large model: 559.9M + 307.5M + sparse ≈ 870M < 1B.

| Blend | Weights | th | Novel F1 | Old F1 |
|---|---|---|---|---|
| **tfidf + svm + xlmrl + mmb_lr8** | 0 / 0 / 0.70 / 0.30 | 0.59 | **0.8202** | 0.8586 |
| tfidf + svm + xlmrl2 + mmb_lr8 | 0.05 / 0.05 / 0.50 / 0.40 | 0.44 | 0.8178 | 0.8611 |

Split-half out-of-sample check (`05_blend_check.py`, 10 stratified splits × 2 directions) + paired bootstrap:

| vs reference | oos gain | gain > 0 | bootstrap 95% CI | P(> 0) |
|---|---|---|---|---|
| + mmb_lr3 on tfidf+svm+xlmrl | −0.0015 | 6/20 | [−0.0034, +0.0043] | 0.60 |
| + mmb_lr5 on tfidf+svm+xlmrl | +0.0002 | 12/20 | [−0.0029, +0.0050] | 0.70 |
| **+ mmb_lr8 on tfidf+svm+xlmrl** | **+0.0031** | **17/20** | [−0.0002, +0.0083] | 0.97 |
| + mmb_lr8 on tfidf+svm+xlmrl2 | +0.0027 | 16/20 | [−0.0010, +0.0076] | 0.92 |

### Relevance — held-out test

| Pipeline | Test |
|---|---|
| Our time-split pipeline (TF-IDF/SVM + XLM-R blends above) | 0.81 |
| mmBERT + bge-reranker fold-soup pipeline (near-dup cluster 5-fold — `team/`) | **0.839** |

---

## Sentiment (3 classes, Macro F1)

Time split: 43,100 train / 6,554 val unique titles. Novel subset 2,110 titles (32%), noise ≈ ±0.005.

### 2026-12-17 — sparse models (old metric)

| Tag | Model | Old val F1 | Notes |
|---|---|---|---|
| tfidf | TF-IDF word(1-2) + char_wb(2-5) + LogReg C=10 | 0.8679 | |
| svm | same features + LinearSVC, calibrated sigmoid cv=5 | **0.8706** | C sweep 0.1 → 6.0, best C=3 |
| nbsvm | NB log-count ratio + LogReg, one-vs-rest | 0.8574 | weakest; weight 0 in every blend |
| lrtune | LogReg grid C × word n-gram × char n-gram | 0.8691 | whole grid 0.864–0.869 → noise |

| Blend | Weights | argmax F1 | + multipliers |
|---|---|---|---|
| tfidf svm nbsvm | 0.05 / 0.95 / 0 | 0.8713 | 0.8723 |
| tfidf svm xlmrl | 0 / 0.55 / 0.45 | **0.8915** | 0.8915 |

The `tfidf svm xlmrl` blend (80% split XLM-R, old val 0.8915) scored **0.824 on the held-out test set**.

### 2026-12-17 — near-duplicate leak in validation (key finding)

- ~49% of val titles have a "twin" in the train part (char_wb 3–5 TF-IDF cosine ≥ 0.8, fitted on the train part).
  The model just remembers them, so old val F1 (0.8915) was far above test (0.824).
- A first fix re-weighted val groups using similarity shares measured on test. It tracked the test set well (0.8231 vs 0.824),
  but **it was withdrawn**: the project constraints forbid any statistic computed on test, even group shares.
- Final metric: **novel F1** (val titles with similarity < 0.6), computed from train part + val only.

| Model | Novel F1 | mid | fam | Old F1 |
|---|---|---|---|---|
| tfidf | 0.6992 | 0.8696 | 0.9654 | 0.8679 |
| svm | 0.6992 | 0.8730 | **0.9692** | 0.8706 |
| xlmrl (xlm-roberta-large, Colab) | **0.7625** | 0.8824 | 0.9543 | 0.8829 |
| blend tfidf/svm/xlmrl 0.05/0.45/0.50 + mult [1.05,1,1] | 0.7736 | 0.8882 | 0.9606 | 0.8905 |

TF-IDF/SVM win on familiar titles (memorization); XLM-R wins on new titles by +0.063.

### 2026-12-17 — mmBERT-base, joint model, calibration

| Experiment | Novel F1 | Verdict |
|---|---|---|
| + mmBERT-base in blend (0.10/0.25/0.55/0.10) | 0.7771 in-sample (+0.0035) | split-half out-of-sample **−0.0020** (4/10) → not used |
| joint 4-class (`05_joint.py`) alone | 0.7544 | weaker than xlmrl |
| tfidf/svm/joint 0.3/0.1/0.6 + mult | 0.7635 | weaker |
| temperature scaling (T fitted on novel val log-loss; xlmrl T = 2.515) | 0.7746 (cal prob) | out-of-sample vs plain: +0.0019, noise |
| log-prob blend | 0.7735 | noise |

### 2026-12-17 — error analysis (novel val group, `experiments/07_error_analysis.py`)

- xlmrl errs on 21.9% of novel titles (svm 27.0%). 66% of xlmrl errors are on the Neytral ↔ Pozitiv border.
- **Label inconsistency:** on 52.6% of the errors the majority label of the 5 nearest train titles equals the model's
  prediction, i.e. the val label disagrees with the labelling convention seen in train (near-identical titles with
  different labels; e.g. some death/crime news Neytral in val but Negative in train).
- Overconfidence: 33% of errors have confidence ≥ 0.99.

### 2026-12-17 — bge-m3, e5-large (H200, lr 2e-5, bs 32, 5 ep, bf16)

| Model | Novel F1 | mid | fam | Old F1 | Params |
|---|---|---|---|---|---|
| xlmrl (reference) | 0.7625 | 0.8824 | 0.9543 | 0.8829 | ~560M |
| bgem3 | **0.7655** | 0.8826 | 0.9662 | 0.8893 | ~568M |
| e5l | 0.7528 | 0.8718 | 0.9633 | 0.8825 | ~560M |

| Blend (one large model) | Weights tfidf / svm / large | Novel F1 (+ mult) | Calibrated |
|---|---|---|---|
| **tfidf + svm + xlmrl** | 0.05 / 0.45 / 0.50 | **0.7736** | **0.7746** |
| tfidf + svm + bgem3 | 0.15 / 0.05 / 0.80 | 0.7682 | 0.7681 |
| tfidf + svm + e5l | 0.00 / 0.45 / 0.55 | 0.7623 | 0.7612 |

### 2026-12-18 — submitted: full-train XLM-R blend → **test ≈0.847**

`python 03_blend.py tfidf svm xlmrl --calibrate` with the xlmrl test predictions from the `--full` model:
T = 2.515, weights tfidf 0.10 / svm 0.20 / xlmrl 0.70, class multipliers [1.05, 1, 0.8], novel F1 0.7746.
**test 0.824 → ≈0.847.**

### 2026-12-18 — DAPT (masked-LM adaptation of xlm-roberta-large on all relevance titles, val excluded)

| Model | Novel | mid | fam | Old |
|---|---|---|---|---|
| xlmrl | **0.7625** | 0.8824 | 0.9543 | 0.8829 |
| xlmrl_dapt | 0.7619 | 0.8813 | **0.9607** | **0.8862** |

Blend out-of-sample DAPT − xlmrl: +0.0006 with multipliers (7/10), −0.0050 without (4/10) → **no reliable gain**.

### 2026-12-18 — team recipe on sentiment (near-dup cluster 5-fold, LLRD, label smoothing, fold soup) + auto_ensemble

Fold file: a title / near-duplicate cluster never crosses folds; cross-fold sim ≥ 0.8 is ~5% (time split: 49%).
Modal H200, bf16, bs 128, llrd 0.92, ls 0.02.

| Job | Model (params) | lr / ep / max_len | OOF raw | nested | soup ↔ fold-avg agreement |
|---|---|---|---|---|---|
| A | xlm-roberta-large (559.9M) | 2.8e-5 / 4 / 64 | 0.8344 | 0.8336 | 96.7% |
| B | bge-reranker-v2-m3 + query (567.8M) | 2.1e-5 / 3 / 96 | 0.8234 | 0.8226 | 97.6% |
| C | mmBERT-base (306.9M) | 3.5e-5 / 4 / 56 | 0.8107 | 0.8080 | 95.5% |
| local | TF-IDF + LogReg C=10 | — | 0.7947 | 0.7968 | — |
| local | TF-IDF + LinearSVC C=3 | — | 0.7879 | 0.7885 | — |

auto_ensemble (≤ 980M): mmBERT 0.230 + XLM-R-L 0.629 + SVM 0.141, 867.25M, nested **0.8430** (fully nested 0.8424;
+0.009 over XLM-R alone).

### 2026-12-18 — variants of the xlm-roberta-large 5-fold recipe (same folds, same params)

| Tag | Change | OOF raw | nested | Δ raw (95% CI, cluster bootstrap) |
|---|---|---|---|---|
| sent_xlmrl_kd5 | baseline | 0.8344 | 0.8336 | — |
| xlmrl_clean (E2) | drop lowest 4% p_true by global OOF | 0.8447 | 0.8440 | +0.0103 — **leaky** (OOF saw the val labels) |
| xlmrl_cleanb (E2b) | same, but fold k's drop list made by fold_k model | 0.8364 | 0.8341 | +0.0020 [−0.003, +0.007] |
| xlmrl_aug (E3) | 30% augmentation (case, tags, quotes/dashes) | 0.8355 | 0.8345 | +0.0011 [−0.003, +0.005] |
| **xlmrl_para (E4)** | 2 LLM paraphrases per title (Qwen3-8B), weight 0.5, own-fold titles only | **0.8453** | **0.8463** | **+0.0109 [+0.005, +0.017]**, up in 5/5 folds |
| xlmrl_pl (E5) | pseudo-labels on relevant=0 titles, conf ≥ 0.97, weight 0.3 | 0.8348 | 0.8336 | +0.0004 [−0.004, +0.005] |

Paraphrases: 99,308 raw → 62,473 after filtering (empty/identical/language/length, overlaps with train and test removed).
auto_ensemble over 9 models: xlmrl_para 0.730 + mmBERT 0.057 + TF-IDF LR 0.214, nested **0.8510**.

### 2026-12-18 — held-out test checks of the 5-fold line

| Submission | Test | vs ≈0.847 |
|---|---|---|
| 5-fold soup ensemble XLM-R + mmBERT + SVM (`kd5_le980m`) | 0.83276 | −0.014 |
| soup + paraphrase ensemble (`exp_le980m`) | 0.83838 | −0.009 |
| xlm-roberta-large on **all** train + 62,473 paraphrases (`--full`, no val), blended 0.70 / svm 0.20 / tfidf 0.10, T = 1 | 0.83816 | **−0.009** |
| same, T = 2.51 | 0.82528 | −0.022 |

Despite +0.011 OOF, paraphrases did not beat the ≈0.847 submission; the fold-soup ensemble lost to one model trained on
all data. Paraphrases did lift the soup ensemble (0.83276 → 0.83838).

### 2026-12-18 — kNN override (replace the label with the nearest train title's label if similarity ≥ S)

Near-dup 5-fold OOF (`experiments/09_knn_override.py`): only 3.0% / 1.15% / 0.13% of val rows reach S = 0.85 / 0.90 / 0.95;
Δ ≈ ±0.0002, no S improves 5/5 folds → not applied.

Time-split val (`10_knn_timesplit.py`, xlmrl):

| S | val F1 | novel | fam | changed (right / wrong) |
|---|---|---|---|---|
| none | 0.8829 | 0.7625 | 0.9543 | 0 |
| **0.80** | **0.8928** | 0.7625 | 0.9739 | 138 (102 / 34) |
| 0.85 | 0.8918 | 0.7625 | 0.9724 | 106 (83 / 21) |
| 0.90 | 0.8910 | 0.7625 | 0.9706 | 81 (67 / 13) |
| 0.95 | 0.8882 | 0.7625 | 0.9650 | 45 (40 / 4) |

On test only 3.6% of rows reach S = 0.80, so the override changes 0.2–0.3% of labels. **No gain on the held-out test set.**

### 2026-12-18 — bge-m3 R-Drop + allmalab/bert-large-aze

| Run | Setup | Result |
|---|---|---|
| bgem3_full / bgem3_full_kd | lr 1.5e-5, llrd 0.92, ls 0.04, 3 ep, max_len 48, R-Drop 0.5; KD teacher = 0.8430 ensemble OOF (α 0.5, T 2) | full-data, no val |
| bgem3_rdrop_kd5 | same, 5-fold + soup (approximate reproduction of the bge_m3_rdrop_v1 recipe) | OOF 0.8407 |
| `bge_m3_rdrop_v1_soup5` | bge-m3 R-Drop 5-fold soup | **test 0.84694 — best sentiment submission** |
| allma_kd5 | allmalab/bert-large-aze (369.4M), lr 3e-5, 4 ep | OOF 0.8286 (Cyrillic 0.6609) |
| blend allma 0.3 + bgem3 0.7 | weight chosen on OOF | OOF 0.8458, nested 0.8454, up in 5/5 folds |
