"""Fine-tune a multilingual encoder on the full (deduplicated) train set. GPU recommended (Colab T4/L4/A100);
the saved checkpoint is used on CPU by inference/predict.py.
transformers 5.x compatible: integer warmup_steps (no warmup_ratio), compute_loss(model, inputs, return_outputs,
num_items_in_batch). Optional focal loss / label smoothing. Tokenizer outputs the model does not accept
(token_type_ids for ModernBERT/mmBERT) are dropped."""
import os, math, inspect
import pandas as pd, torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer,
                          DataCollatorWithPadding)
from common import LABELS, L2I, TARGET, SEED


def focal_ce(logits, labels, gamma=0.0, label_smoothing=0.0):
    logits = logits.float()
    ce = F.cross_entropy(logits, labels, reduction="none", label_smoothing=label_smoothing)
    if gamma > 0:
        p_true = torch.softmax(logits, -1).gather(1, labels[:, None]).squeeze(1)
        ce = (1.0 - p_true).clamp(min=0).pow(gamma) * ce
    return ce.mean()


class LossTrainer(Trainer):
    def __init__(self, *a, focal_gamma=0.0, label_smoothing=0.0, **kw):
        super().__init__(*a, **kw); self.focal_gamma, self.label_smoothing = focal_gamma, label_smoothing

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.focal_gamma == 0 and self.label_smoothing == 0:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        labels = inputs.pop("labels"); outputs = model(**inputs)
        loss = focal_ce(outputs.logits, labels, self.focal_gamma, self.label_smoothing)
        return (loss, outputs) if return_outputs else loss


def model_inputs(model, enc):
    ok = set(inspect.signature(model.forward).parameters)
    return {k: v for k, v in enc.items() if k in ok}


def train_transformer(train_df: pd.DataFrame, out_dir: str, model_name: str = "xlm-roberta-large",
                      epochs: float = 3, lr: float = 1e-5, bs: int = 32, max_len: int = 64, warmup: float = 0.06,
                      focal_gamma: float = 0.0, label_smoothing: float = 0.0, seed: int = SEED):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I)
    print(f"[{model_name}] params {sum(p.numel() for p in model.parameters()):,} | train {len(train_df)}")

    class DS(Dataset):
        def __init__(self, texts, labels):
            self.enc = model_inputs(model, tok(list(texts), truncation=True, max_length=max_len)); self.labels = labels
        def __len__(self): return len(self.labels)
        def __getitem__(self, i):
            d = {k: v[i] for k, v in self.enc.items()}; d["labels"] = int(self.labels[i]); return d

    steps = math.ceil(len(train_df) / bs) * epochs
    targs = TrainingArguments(
        output_dir=out_dir + "_tmp", num_train_epochs=epochs, learning_rate=lr, per_device_train_batch_size=bs,
        warmup_steps=int(warmup * steps), weight_decay=0.01, lr_scheduler_type="linear",
        fp16=torch.cuda.is_available(), seed=seed, data_seed=seed, eval_strategy="no", save_strategy="no",
        logging_steps=100, report_to="none", dataloader_num_workers=0 if os.name == "nt" else 2)
    trainer = LossTrainer(model=model, args=targs, train_dataset=DS(train_df.title.values, train_df[TARGET].map(L2I).values),
                          data_collator=DataCollatorWithPadding(tok), focal_gamma=focal_gamma, label_smoothing=label_smoothing)
    trainer.train()
    trainer.save_model(out_dir); tok.save_pretrained(out_dir)
    print(f"[{model_name}] saved -> {out_dir}")
