"""Evaluation metrics stub.

TODO (Ecos-06):
  - compute_wer(predictions, references) -> float   (via evaluate library)
  - compute_cer(predictions, references) -> float
  - compute_bleu(predictions, references) -> dict
  - compute_chrf(predictions, references) -> dict
  - evaluate_cascade(audio_paths, transcripts, translations, pipeline) -> dict
      * end-to-end: audio -> final translated text, comparing vs ground truth
  - write_results(metrics_dict, output_path) -> None  (JSONL log)
"""
from __future__ import annotations


def compute_wer(predictions: list[str], references: list[str]) -> float:
    raise NotImplementedError("Ecos-06: implement compute_wer")


def compute_bleu(predictions: list[str], references: list[list[str]]) -> dict:
    raise NotImplementedError("Ecos-06: implement compute_bleu")
