"""The default training and tuning recipes."""

from __future__ import annotations

from typing import Dict


DEFAULT_TRAINING_RECIPE: Dict[str, object] = {
    "optimizer": "adamw",
    "weight_decay": 0.05,
    "betas": [0.9, 0.999],
    "scheduler": "cosine",
    "warmup_ratio": 0.1,
    "grad_clip_norm": 1.0,
    "layer_wise_lr_decay": 0.75,
    "label_smoothing": 0.1,
}


DEFAULT_TUNING_RECIPE: Dict[str, object] = {
    "optimizer": "adamw",
    "weight_decay": 0.01,
    "betas": [0.9, 0.999],
    "scheduler": "cosine",
    # [WS-A A4] tuning inherits the finetune recipe's proven conditioning
    # (the same peak lr wrecked a pretrained backbone at LLRD 1.0/no-warmup).
    "warmup_ratio": DEFAULT_TRAINING_RECIPE["warmup_ratio"],
    "grad_clip_norm": 1.0,
    "layer_wise_lr_decay": DEFAULT_TRAINING_RECIPE["layer_wise_lr_decay"],
    "label_smoothing": 0.0,
}
