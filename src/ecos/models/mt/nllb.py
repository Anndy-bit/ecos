"""NLLB-200 machine translation stub.

TODO (Ecos-05):
  - load_model(config: MtConfig, profile: HardwareProfile) -> PeftModel
      * NllbForConditionalGeneration + LoRA
  - translate(text, src_lang, tgt_lang, model, tokenizer, config) -> str
  - build_trainer(model, datasets, config, profile) -> Seq2SeqTrainer
      * compute_metrics: BLEU + chrF via evaluate
  - back_translate(text, model, tokenizer, config) -> str
      [for data augmentation: es->emb->es round-trip]
"""
from __future__ import annotations


def load_model(config, profile):
    raise NotImplementedError("Ecos-05: implement NLLB LoRA loader")


def translate(text: str, src_lang: str, tgt_lang: str, model, tokenizer, config) -> str:
    raise NotImplementedError("Ecos-05: implement translate")
