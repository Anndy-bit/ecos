"""Cascade inference pipeline stub.

Pipeline: audio -> ASR -> texto_src -> MT -> texto_tgt [-> TTS -> audio_tgt]

TODO (Ecos-06):
  - CascadePipeline(asr_model, mt_model, tts_model=None)
      * translate_audio(audio_path, src_lang, tgt_lang) -> TranslationResult
      * TranslationResult: transcript, translation, audio_out (optional)
  - Load models from ONNX (for mobile export path) or PyTorch (dev path)
  - Latency logging per stage
  - Batch inference support
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass
class TranslationResult:
    transcript: str
    translation: str
    audio_out: Optional[bytes] = None  # WAV bytes if TTS is active


class CascadePipeline:
    """Placeholder; implement in Ecos-06."""

    def __init__(self, asr_model, mt_model, tts_model=None):
        raise NotImplementedError("Ecos-06: implement CascadePipeline")

    def translate_audio(self, audio_path: str, src_lang: str, tgt_lang: str) -> TranslationResult:
        raise NotImplementedError("Ecos-06: implement translate_audio")
