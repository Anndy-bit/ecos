"""Typed config schemas for every Ecos stage (Pydantic v2)."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class HardwareConfig(BaseModel):
    """Controls device selection and global reproducibility seed."""

    profile: str = "auto"
    """'auto' | 'cpu' | 'low_vram' | 'mid_vram' | 'high_vram'"""
    seed: int = 42

    @field_validator("profile")
    @classmethod
    def _valid_profile(cls, v: str) -> str:
        valid = {"auto", "cpu", "low_vram", "mid_vram", "high_vram"}
        if v not in valid:
            raise ValueError(f"profile must be one of {valid}, got '{v}'")
        return v


class DataConfig(BaseModel):
    raw_dir: Path
    manifest_dir: Path
    audio_ext: str = "wav"
    languages: list[str] = ["es", "emb"]

    @field_validator("raw_dir", "manifest_dir", mode="before")
    @classmethod
    def _expand(cls, v: str | Path) -> Path:
        return Path(v).expanduser()


class PreprocessConfig(BaseModel):
    sample_rate: int = 16_000
    n_mfcc: int = 80
    n_fft: int = 400
    hop_length: int = 160
    max_duration_sec: float = 30.0
    augmentation: bool = True
    augment_noise_snr_db: float = 15.0
    augment_speed_min: float = 0.9
    augment_speed_max: float = 1.1

    @model_validator(mode="after")
    def _speed_range_valid(self) -> "PreprocessConfig":
        if self.augment_speed_min >= self.augment_speed_max:
            raise ValueError("augment_speed_min must be less than augment_speed_max")
        return self


class LoraConfig(BaseModel):
    r: int = 8
    lora_alpha: int = 16
    target_modules: list[str] = ["q_proj", "v_proj"]
    lora_dropout: float = 0.05
    bias: Literal["none", "all", "lora_only"] = "none"

    @field_validator("r", "lora_alpha")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("must be > 0")
        return v


class TrainConfig(BaseModel):
    output_dir: Path
    num_train_epochs: int = 10
    learning_rate: float = 5e-5
    warmup_steps: int = 500
    save_steps: int = 500
    eval_steps: int = 500
    logging_steps: int = 50
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    max_grad_norm: float = 1.0

    @field_validator("output_dir", mode="before")
    @classmethod
    def _expand(cls, v: str | Path) -> Path:
        return Path(v).expanduser()


class AsrConfig(BaseModel):
    model_id: str = "openai/whisper-small"
    language_src: str = "es"
    task: Literal["transcribe", "translate"] = "transcribe"
    train: TrainConfig
    lora: Optional[LoraConfig] = Field(default_factory=LoraConfig)


class MtConfig(BaseModel):
    model_id: str = "facebook/nllb-200-distilled-600M"
    src_lang: str = "spa_Latn"
    tgt_lang: str = "emb_Latn"
    max_length: int = 256
    num_beams: int = 4
    train: TrainConfig
    lora: Optional[LoraConfig] = Field(default_factory=LoraConfig)


class CommandsConfig(BaseModel):
    num_classes: int = 10
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    train: TrainConfig


class TtsConfig(BaseModel):
    """TODO (Ecos-09): TTS synthesis config."""

    model_id: str = "facebook/mms-tts-spa"
    sample_rate: int = 16_000


class ExportConfig(BaseModel):
    output_dir: Path
    opset_version: int = 17
    quantization: Literal["none", "int8", "fp16"] = "int8"
    models_to_export: list[str] = ["asr", "mt"]

    @field_validator("output_dir", mode="before")
    @classmethod
    def _expand(cls, v: str | Path) -> Path:
        return Path(v).expanduser()


class EcosConfig(BaseModel):
    """Root config. Only the sections present in the YAML are validated."""

    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    data: Optional[DataConfig] = None
    preprocess: Optional[PreprocessConfig] = None
    asr: Optional[AsrConfig] = None
    mt: Optional[MtConfig] = None
    commands: Optional[CommandsConfig] = None
    tts: Optional[TtsConfig] = None
    export: Optional[ExportConfig] = None
