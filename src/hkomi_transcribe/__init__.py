"""hKomi Transcribe: inference, subtitle export, and evaluation utilities."""

from .subtitles import (
    export_subtitles,
    format_ass,
    format_json,
    format_srt,
    format_vtt,
)
from .transcribe import (
    MODELS,
    SAMPLE_RATE,
    TranscriptionResult,
    WordSegment,
    load_audio,
    load_model,
    normalize_pcm,
    resolve_model_id,
    transcribe_audio,
    transcribe_file,
)

__version__ = "0.1.0"

__all__ = [
    "MODELS",
    "SAMPLE_RATE",
    "TranscriptionResult",
    "WordSegment",
    "export_subtitles",
    "format_ass",
    "format_json",
    "format_srt",
    "format_vtt",
    "load_audio",
    "load_model",
    "normalize_pcm",
    "resolve_model_id",
    "transcribe_audio",
    "transcribe_file",
]
