# Relevance — models and licenses

Licenses were checked on 2026-12-17 on each model's Hugging Face model card: the Hub API `cardData.license`, the `license:` tag and the README YAML `license:` line. A second, independent check also covered the base models. All three sources agree for every model below.

| Model | Tags in this project | Params (with classification head) | License | Link |
|---|---|---|---|---|
| FacebookAI/xlm-roberta-large | `xlmrl` (Colab), `xlmrl2`, `xlmrl2_full`, `joint` (from `sentiment/05_joint.py`) | ~560M | MIT | https://huggingface.co/FacebookAI/xlm-roberta-large |
| BAAI/bge-m3 | `bgem3` | ~568M (position embeddings for 8194 tokens) | MIT | https://huggingface.co/BAAI/bge-m3 |
| intfloat/multilingual-e5-large | `e5l` | ~560M | MIT | https://huggingface.co/intfloat/multilingual-e5-large |
| TF-IDF + LogisticRegression (scikit-learn) | `tfidf` | 448,605 coefficients | BSD-3-Clause (scikit-learn) | https://scikit-learn.org |
| TF-IDF + LinearSVC, sigmoid-calibrated, 5 folds (scikit-learn) | `svm` | 2,243,025 coefficients (5 × 448,605) | BSD-3-Clause (scikit-learn) | https://scikit-learn.org |

Notes
- bge-m3 and multilingual-e5-large are both built on xlm-roberta-large (MIT). The chain is stated on their cards: bge-m3 comes from xlm-roberta-large via bge-m3-retromae and bge-m3-unsupervised, all MIT. e5 is "initialized from xlm-roberta-large".
- No repo has its own LICENSE file. The license is declared in the card metadata. MIT's only condition is to keep the copyright and permission notice when the weights are redistributed.
- Training-data note, not a term of the model license: the authors of bge-m3 and e5 fine-tuned them on data that includes MS MARCO, whose site says it is "intended for non-commercial research purposes only". The model licenses themselves (MIT) contain no non-commercial clause.
- Parameter limit (≤ 1B for the whole inference pipeline): xlm-roberta-large, bge-m3, e5-large and joint are all ~560M "large" models. **Only one of them may be in a blend.** A large model plus tfidf and svm is ≈ 563M.

## jhu-clsp/mmBERT-base (tag mmb_lr*)
- https://huggingface.co/jhu-clsp/mmBERT-base — license **MIT** (model card YAML + HF API tag `license:mit`), not gated. ModernBERT, 22 layers, hidden 768, Gemma-2 tokenizer (256k vocab), ~307.5M params (embeddings ~197M). Weights: `pytorch_model.bin`.
- Base-size: can share a blend with ONE large model (559.9M + 307.5M + sparse ≈ 870M < 1B).
