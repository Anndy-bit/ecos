"""Ecos CLI — entry point for all commands.

Usage: ecos <command> [options]
Run `ecos --help` for the full list.
"""
from __future__ import annotations

import typer
from rich.console import Console

from ecos.hardware import detect_vram_gb, get_device, select_profile
from ecos.utils import setup_logging

app = typer.Typer(name="ecos", help="Ecos — Emberá Katío <-> Español voice translation pipeline")
console = Console()


@app.callback()
def _global(
    config: str = typer.Option(None, "--config", "-c", help="Path to YAML config file"),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level"),
) -> None:
    setup_logging(log_level)


@app.command()
def info() -> None:
    """Show detected hardware profile."""
    device = get_device()
    vram = detect_vram_gb()
    profile = select_profile(vram, device)
    console.print(f"[bold]Device:[/bold] {device}")
    console.print(f"[bold]VRAM:[/bold] {f'{vram:.1f} GB' if vram else 'N/A'}")
    console.print(f"[bold]Profile:[/bold] {profile.name}")
    console.print(f"  batch_size={profile.batch_size}  precision={profile.precision}")
    console.print(f"  gradient_checkpointing={profile.gradient_checkpointing}  use_lora={profile.use_lora}")


@app.command()
def ingest(
    config: str = typer.Argument(..., help="Path to YAML config (must include data section)"),
) -> None:
    """TODO (Ecos-01): parse raw bilingual JSON into manifests."""
    raise NotImplementedError("Ecos-01: implement ingest command")


@app.command()
def preprocess(
    config: str = typer.Argument(..., help="Path to YAML config"),
) -> None:
    """TODO (Ecos-02): extract MFCC / log-mel features from audio manifests."""
    raise NotImplementedError("Ecos-02: implement preprocess command")


@app.command("train-asr")
def train_asr(
    config: str = typer.Argument(..., help="Path to YAML config with asr section"),
) -> None:
    """TODO (Ecos-03): fine-tune Whisper for ASR."""
    raise NotImplementedError("Ecos-03: implement train-asr command")


@app.command("train-mt")
def train_mt(
    config: str = typer.Argument(..., help="Path to YAML config with mt section"),
) -> None:
    """TODO (Ecos-05): fine-tune NLLB-200 for MT."""
    raise NotImplementedError("Ecos-05: implement train-mt command")


@app.command("train-commands")
def train_commands(
    config: str = typer.Argument(..., help="Path to YAML config with commands section"),
) -> None:
    """TODO (Ecos-04): train RNN audio command classifier."""
    raise NotImplementedError("Ecos-04: implement train-commands command")


@app.command()
def evaluate(
    config: str = typer.Argument(..., help="Path to YAML config"),
) -> None:
    """TODO (Ecos-06): run end-to-end pipeline evaluation."""
    raise NotImplementedError("Ecos-06: implement evaluate command")


@app.command()
def export(
    config: str = typer.Argument(..., help="Path to YAML config with export section"),
) -> None:
    """TODO (Ecos-07): export models to ONNX and quantize."""
    raise NotImplementedError("Ecos-07: implement export command")


@app.command()
def infer(
    audio: str = typer.Argument(..., help="Path to input audio file"),
    config: str = typer.Option(..., "--config", "-c", help="Path to YAML config"),
) -> None:
    """TODO (Ecos-06): run cascade inference on a single audio file."""
    raise NotImplementedError("Ecos-06: implement infer command")


if __name__ == "__main__":
    app()
