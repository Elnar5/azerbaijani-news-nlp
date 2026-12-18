"""Shared training helpers for 02_transformer.py and 05_joint.py (transformers 5.x compatible).
- LossTrainer: Trainer with optional focal loss (--focal_gamma) and label smoothing (--label_smoothing).
- model_inputs(): keep only the tokenizer outputs the model's forward() accepts (e.g. ModernBERT / mmBERT has
  no token_type_ids), so the same code works for XLM-R, mDeBERTa and ModernBERT encoders."""
import inspect
import torch
import torch.nn.functional as F
from transformers import Trainer


def focal_ce(logits, labels, gamma=0.0, label_smoothing=0.0):
    """Mean of (1 - p_true)^gamma * CE(label-smoothed). gamma=0 -> plain (smoothed) cross-entropy.
    Computed in float32 (safe under fp16 autocast)."""
    logits = logits.float()
    ce = F.cross_entropy(logits, labels, reduction="none", label_smoothing=label_smoothing)
    if gamma > 0:
        p_true = torch.softmax(logits, -1).gather(1, labels[:, None]).squeeze(1)
        ce = (1.0 - p_true).clamp(min=0).pow(gamma) * ce
    return ce.mean()


class LossTrainer(Trainer):
    """compute_loss signature of transformers 5.x: (model, inputs, return_outputs=False, num_items_in_batch=None)."""
    def __init__(self, *a, focal_gamma=0.0, label_smoothing=0.0, **kw):
        super().__init__(*a, **kw)
        self.focal_gamma, self.label_smoothing = focal_gamma, label_smoothing

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.focal_gamma == 0 and self.label_smoothing == 0:      # default HF cross-entropy path
            return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                        num_items_in_batch=num_items_in_batch)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = focal_ce(outputs.logits, labels, self.focal_gamma, self.label_smoothing)
        return (loss, outputs) if return_outputs else loss


def model_inputs(model, enc):
    """Drop tokenizer outputs the model does not accept (token_type_ids for ModernBERT, etc.)."""
    ok = set(inspect.signature(model.forward).parameters)
    return {k: v for k, v in enc.items() if k in ok}
