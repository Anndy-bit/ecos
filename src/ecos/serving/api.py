"""FastAPI development server stub.

TODO (Ecos-08):
  - POST /translate/audio  — multipart audio upload -> TranslationResult (JSON)
  - POST /translate/text   — {text, src_lang, tgt_lang} -> {translation}
  - GET  /health           — returns device + loaded model info
  - Lifespan handler: load CascadePipeline on startup, unload on shutdown
  - This is a DEVELOPMENT tool only; mobile runs models via ONNX Runtime directly.
"""
from __future__ import annotations
