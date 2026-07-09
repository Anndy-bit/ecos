"""Whisper ASR fine-tuning stub.

TODO (Ecos-03):
  - load_model(config: AsrConfig, profile: HardwareProfile) -> PeftModel
      * WhisperForConditionalGeneration + get_peft_model(lora_config)
      * cast to bf16/fp16 per profile
  - build_trainer(model, datasets, config, profile) -> Seq2SeqTrainer
      * Seq2SeqTrainingArguments (fp16/bf16, gradient_checkpointing from profile)
      * DataCollatorSpeechSeq2Seq
      * compute_metrics: WER via evaluate
  - train(config, profile) -> None   [entry point called by CLI]
  - transcribe(audio_path, model, processor) -> str
"""
from __future__ import annotations


def load_model(config, profile):
    raise NotImplementedError("Ecos-03: implement Whisper LoRA loader")


def transcribe(audio_path: str, model, processor) -> str:
    raise NotImplementedError("Ecos-03: implement transcribe")
