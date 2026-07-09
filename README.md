# Ecos — Traducción de voz Emberá Katío ↔ Español

Pipeline de traducción bidireccional de voz para ejecutar **offline en un móvil Flutter**, diseñado para veredas sin internet. Backend en Python con fine-tuning de modelos preentrenados (Whisper + NLLB-200) via LoRA/PEFT.

## Arquitectura en cascada

```
audio_entrada
     │
     ▼
┌─────────────┐
│  ASR (Ecos-03)│  Whisper fine-tuned  →  texto_origen
│  voz → texto │  (es o emb)
└─────────────┘
     │
     ▼
┌─────────────┐
│  MT (Ecos-05) │  NLLB-200 fine-tuned  →  texto_destino
│  texto→texto  │  bidireccional: es↔emb
└─────────────┘
     │
     ▼
┌─────────────┐
│ TTS (Ecos-09) │  opcional: texto → audio de salida
│  texto → voz  │
└─────────────┘

[Aparte] Clasificador RNN de comandos de audio (Ecos-04)
```

Cada etapa se entrena, evalúa y exporta **de forma independiente**.  
El export final produce modelos ONNX cuantizados (INT8) para ONNX Runtime en Flutter.

## Autoselección de hardware

Al arrancar, `ecos.hardware` detecta el dispositivo y elige un perfil automáticamente:

| VRAM detectada | Perfil     | batch_size | precisión | LoRA | grad_ckpt |
|---------------|------------|-----------|-----------|------|-----------|
| CPU / sin GPU | `cpu`      | 1         | fp32      | ✗    | ✗         |
| < 6 GB        | `low_vram` | 2         | fp16      | ✓    | ✓         |
| 6–16 GB       | `mid_vram` | 8         | bf16      | ✓    | ✓         |
| > 16 GB       | `high_vram`| 32        | bf16      | ✓    | ✗         |

Se puede forzar un perfil con `hardware.profile: low_vram` en el YAML o con la variable de entorno `ECOS__HARDWARE__PROFILE=low_vram`.

Multi-GPU vía `accelerate` sin cambios en el código.

## Instalación

```bash
# Con uv (recomendado)
uv pip install -e ".[dev]"

# O con pip
pip install -e ".[dev]"
```

## Comandos de ejemplo

```bash
# Ver hardware detectado y perfil seleccionado
ecos info

# O con make
make info
```

## Tests

```bash
make test          # tests unitarios (funciona en CPU, sin GPU)
make test-cov      # con cobertura
```

Los tests de hardware y config corren completamente en CPU y no requieren GPU ni datos.

## Fases del proyecto

| Prompt  | Fase                        | Estado     |
|---------|-----------------------------|------------|
| Ecos-00 | Scaffolding + hardware + config | ✅ Hecho |
| Ecos-01 | Ingesta de datos y schema   | 🔲 Pendiente |
| Ecos-02 | Preprocesamiento de señal   | 🔲 Pendiente |
| Ecos-03 | ASR: fine-tune Whisper      | 🔲 Pendiente |
| Ecos-04 | Clasificador RNN comandos   | 🔲 Pendiente (opcional) |
| Ecos-05 | MT: fine-tune NLLB-200      | 🔲 Pendiente |
| Ecos-06 | Pipeline cascada + eval e2e | 🔲 Pendiente |
| Ecos-07 | Export ONNX + cuantización  | 🔲 Pendiente |
| Ecos-08 | API FastAPI + CLI completa  | 🔲 Pendiente (opcional) |
| Ecos-09 | TTS: síntesis de voz        | 🔲 Pendiente |

**Camino mínimo viable:** 00 → 01 → 02 → 03 → 05 → 06 → 07

## Estructura del proyecto

```
ecos/
├── pyproject.toml
├── Makefile
├── configs/
│   ├── base.yaml
│   ├── preprocess.yaml
│   ├── asr.yaml
│   ├── mt.yaml
│   ├── commands.yaml
│   └── export.yaml
├── src/ecos/
│   ├── hardware/       ← autodetección device + perfiles VRAM
│   ├── config/         ← schemas Pydantic + cargador YAML
│   ├── utils/          ← logging, seeds, paths, io
│   ├── ingestion/      ← parseo JSON → manifests   [Ecos-01]
│   ├── preprocessing/  ← MFCC, espectrogramas       [Ecos-02]
│   ├── datasets/       ← HF Datasets desde manifests [Ecos-01/02]
│   ├── models/
│   │   ├── asr/        ← Whisper fine-tune          [Ecos-03]
│   │   ├── mt/         ← NLLB fine-tune             [Ecos-05]
│   │   ├── commands/   ← clasificador RNN            [Ecos-04]
│   │   └── tts/        ← síntesis de voz            [Ecos-09]
│   ├── training/       ← utilidades de entrenamiento [Ecos-03]
│   ├── evaluation/     ← WER, BLEU, chrF, e2e       [Ecos-06]
│   ├── pipeline/       ← cascada de inferencia      [Ecos-06]
│   ├── export/         ← ONNX + cuantización        [Ecos-07]
│   ├── serving/        ← API FastAPI dev             [Ecos-08]
│   └── cli/            ← comandos typer
└── tests/
```
