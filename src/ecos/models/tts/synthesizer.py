"""TTS synthesis stub.

TODO (Ecos-09):
  - load_model(config: TtsConfig) -> (model, processor)
      * Start with facebook/mms-tts-spa for Spanish
      * Emberá Katío TTS may require fine-tuning or a custom vocoder
  - synthesize(text, model, processor, output_path) -> np.ndarray
  - Closes the voz -> texto -> texto -> voz full round-trip pipeline
"""
from __future__ import annotations


def synthesize(text: str, model, processor, output_path: str | None = None):
    raise NotImplementedError("Ecos-09: implement synthesize")
