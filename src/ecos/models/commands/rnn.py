"""RNN command classifier stub.

TODO (Ecos-04):
  - AudioCommandRNN(nn.Module): GRU/LSTM over MFCC frames -> num_classes
  - train(config: CommandsConfig, profile: HardwareProfile) -> None
  - predict(audio_path, model) -> str  (command label)
  - Labels defined in configs/commands.yaml (e.g., "start", "stop", "repeat", ...)
"""
from __future__ import annotations

import torch.nn as nn


class AudioCommandRNN(nn.Module):
    """Placeholder RNN classifier; implement in Ecos-04."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, num_classes: int):
        super().__init__()
        # TODO (Ecos-04): build GRU + linear head
        raise NotImplementedError("Ecos-04: implement AudioCommandRNN")

    def forward(self, x):
        raise NotImplementedError("Ecos-04: implement forward")
