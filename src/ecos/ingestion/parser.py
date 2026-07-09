"""Ingestion stub — parse raw bilingual JSON into audio manifests.

TODO (Ecos-01):
  - Define the raw JSON schema (utterance id, audio path, transcript, language)
  - Implement parse_dataset(json_path, manifest_dir) -> list[ManifestEntry]
  - Add train/dev/test split logic
  - Handle Emberá Katío script normalization
  - Write manifest as JSONL files consumable by datasets/ module
"""
from __future__ import annotations


def parse_dataset(json_path: str, manifest_dir: str) -> None:
    raise NotImplementedError("Ecos-01: implement parse_dataset")
