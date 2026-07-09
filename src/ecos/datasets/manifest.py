"""Dataset manifest stub.

TODO (Ecos-01):
  - Define ManifestEntry (pydantic): id, audio_path, transcript, language, duration_sec
  - load_manifest(path) -> list[ManifestEntry]
  - build_hf_dataset(manifest, feature_extractor, config) -> datasets.Dataset
  - DataCollatorSpeechSeq2Seq for Whisper fine-tuning
"""
from __future__ import annotations


def load_manifest(path: str):
    raise NotImplementedError("Ecos-01: implement load_manifest")
