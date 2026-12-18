# Team pipeline — near-dup 5-fold, KD student, fold soup, auto-ensemble

The mmBERT + bge-reranker fold-soup pipeline built with it gave the
best relevance score (**test 0.839**, vs 0.81 for our time-split pipeline), and its bge-m3 R-Drop 5-fold soup gave the
best sentiment score (**test 0.84694**). Most scripts run on a cloud GPU (Modal); paths are relative to this folder (`team/`)
unless the docstring says otherwise.

## Idea

1. **Near-duplicate cluster folds.** Titles are grouped into near-duplicate clusters, and a cluster never crosses a
   fold (StratifiedGroupKFold, 5 folds). Cross-fold near-duplicates fall from ~49% (time split) to ~5%, so out-of-fold
   (OOF) F1 tracks new titles. All scripts read `work/splits/<track>_neardup_folds.csv` (`id,fold`).
2. **Student training** (`cloud_train_student_kd.py`): full fine-tuning with layer-wise LR decay (LLRD 0.92), label
   smoothing, optional R-Drop, length-grouped batches, and optional **knowledge distillation** from a teacher's OOF
   logits (`--teacher-oof`, α 0.5, T 2). Every fold starts from the same head, so the 5 fold models can be averaged into
   one **soup** checkpoint (counts once towards the 1B limit).
3. **Teacher** (`cloud_train_teacher.py`): a larger model (LoRA / QLoRA) that only produces OOF logits for KD. It never
   reads test and is not used at inference.
4. **Auto-ensemble** (`work/auto_ensemble.py`): z-scores each model's logits (statistics from OOF only), searches weights
   (random Dirichlet + Nelder-Mead) and class biases with nested CV, under a ≤ 980M parameter budget, and writes a
   submission + `ensemble_config.json`.

## Files

| File | What it does |
|---|---|
| `work/cloud_train_student_kd.py` | 5-fold student trainer (LLRD, LS, R-Drop, KD, LoRA, soup) |
| `work/cloud_train_student_kd_exp.py` | same + `--drop-ids`, `--aug-prob`, `--extra-csv` (label cleaning, augmentation, paraphrases, pseudo-labels; experiments E2–E5) |
| `work/cloud_train_teacher.py` | KD teacher, OOF logits only |
| `work/auto_ensemble.py` | budgeted ensemble search + teacher-OOF export |
| `work/build_extra.py` | builds the `--extra-csv` files (paraphrases / pseudo-labels), test titles removed |
| `work/experiments/clean_insample.py` | E2b: leak-free label cleaning list |
| `work/experiments/pl_label.py` | E5: pseudo-labels for relevant=0 titles |
| `work/sent_ensemble_config*.json` | chosen sentiment ensembles (weights, z-score stats, params) |
| `fetch_and_manifest.sh` | download OOF/test logits from the Modal volume, write `work/sent_manifest.json` |

Not included: the script that built the near-dup fold files (we only had its CSV output, which is derived from the
the dataset and therefore not published), model weights and logits.

## Data layout

`auto_ensemble.py` and the trainers read `team/data/<track>_train.csv` and `team/data/test.csv`
(`--data-dir`, default `data`), and `team/work/splits/<track>_neardup_folds.csv` (`--splits-dir`).
Outputs go to `team/work/arena/` and `outputs/`, both git-ignored.

## Run

```bash
# 5-fold student + soup (GPU)
python work/cloud_train_student_kd.py --track sentiment --model xlm-roberta-large --folds 0 1 2 3 4 \
    --lr 2.8e-5 --llrd 0.92 --out-dir outputs/sent_xlmrl_kd5
# ensemble under the parameter budget
python work/auto_ensemble.py --help
```

Sentiment results with this pipeline (OOF): XLM-R-large 0.8344, bge-reranker-v2-m3 0.8234, mmBERT-base 0.8107,
ensemble nested 0.8430; with LLM paraphrases 0.8510. On the held-out test set: soup ensemble 0.83276, with paraphrases
0.83838, both below the single full-train XLM-R blend (≈0.847) and the bge-m3 R-Drop soup (0.84694). See [../docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md).
