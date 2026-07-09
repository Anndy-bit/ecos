"""Audio preprocessing stub.

TODO (Ecos-02):
  - load_audio(path, sample_rate) -> np.ndarray  (resample via torchaudio)
  - extract_mfcc(waveform, config: PreprocessConfig) -> np.ndarray
  - extract_log_mel(waveform, config) -> np.ndarray  (for Whisper)
  - augment_waveform(waveform, config) -> np.ndarray
      * add noise (SNR-controlled)
      * time stretch (speed perturbation)
      * SpecAugment (frequency/time masking on the spectrogram)
  - batch_preprocess(manifest_path, config, output_dir) -> None
"""
from __future__ import annotations


def load_audio(path: str, sample_rate: int = 16_000):
    raise NotImplementedError("Ecos-02: implement load_audio")


def extract_log_mel(waveform, config):
    raise NotImplementedError("Ecos-02: implement extract_log_mel")
