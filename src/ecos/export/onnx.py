"""ONNX export and quantization stub.

TODO (Ecos-07):
  - export_to_onnx(model, config: ExportConfig) -> Path
      * Use optimum.exporters.onnx for HF models (Whisper encoder/decoder, NLLB)
      * opset_version from config
  - quantize_onnx(onnx_path, config: ExportConfig) -> Path
      * INT8 static/dynamic quantization via onnxruntime.quantization
      * FP16 fallback for GPU-capable mobile (e.g., Snapdragon)
  - validate_onnx(onnx_path, test_input) -> bool
      * Run inference through onnxruntime and compare output vs PyTorch model
  - bundle_for_flutter(export_dir) -> Path
      * Package models + vocab + configs into a single archive
"""
from __future__ import annotations
from pathlib import Path


def export_to_onnx(model, config) -> Path:
    raise NotImplementedError("Ecos-07: implement export_to_onnx")


def quantize_onnx(onnx_path: Path, config) -> Path:
    raise NotImplementedError("Ecos-07: implement quantize_onnx")
