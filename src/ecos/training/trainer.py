"""Shared training utilities stub.

TODO (Ecos-03):
  - build_training_args(config: TrainConfig, profile: HardwareProfile) -> TrainingArguments
      * inject fp16/bf16, gradient_checkpointing, batch_size from profile
      * use accelerate for multi-GPU without code changes
  - EarlyStopping callback
  - Checkpoint versioning: save config + profile snapshot alongside model weights
  - WandB / TensorBoard hooks (optional, behind a flag)
"""
from __future__ import annotations


def build_training_args(config, profile):
    raise NotImplementedError("Ecos-03: implement build_training_args")
