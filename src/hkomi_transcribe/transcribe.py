"""Model loading, audio loading, and transcription with native word timestamps."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

SAMPLE_RATE = 16000

MODELS = {
    "nano": "hKomi/hkomi-transcribe-nano-ja",
    "pico": "hKomi/hkomi-transcribe-pico-ja",
}


@dataclass
class WordSegment:
    text: str
    start: float
    end: float


@dataclass
class TranscriptionResult:
    text: str
    words: list[WordSegment] = field(default_factory=list)
    duration_s: float = 0.0
    inference_s: float = 0.0
    model_id: str = ""
    mode: str = "verbatim"


def resolve_model_id(model: str) -> str:
    """Resolve a shorthand name or pass through a Hub repo ID / local path."""
    return MODELS.get(model, model)


def normalize_pcm(wav: np.ndarray) -> np.ndarray:
    """Convert signed/unsigned PCM or float audio to float32 in [-1.0, 1.0]."""
    arr = np.asarray(wav)
    if arr.dtype.kind == "f":
        out = np.nan_to_num(arr.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
        return np.ascontiguousarray(np.clip(out, -1.0, 1.0))
    if arr.dtype.kind == "u":
        # Unsigned PCM is centered at half the range (uint8 -> 128), not zero.
        mid = (float(np.iinfo(arr.dtype).max) + 1.0) / 2.0
        out = (arr.astype(np.float32) - mid) / mid
    elif arr.dtype.kind == "i":
        out = arr.astype(np.float32) / float(-np.iinfo(arr.dtype).min)
    else:
        out = arr.astype(np.float32)
    return np.ascontiguousarray(np.clip(out, -1.0, 1.0))


def load_audio(path: str | Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Read audio as 16 kHz mono float32, resampling with a polyphase filter."""
    import soundfile as sf
    from scipy.signal import resample_poly

    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1) if wav.shape[1] > 1 else wav[:, 0]
    if mono.size > 0 and sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        mono = resample_poly(mono, target_sr // g, sr // g)
    return np.ascontiguousarray(mono, dtype=np.float32)


def _resolve_device(torch: Any, device: str | None) -> str:
    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _resolve_dtype(torch: Any, dtype: str, device: str) -> Any:
    if dtype == "auto":
        if device.startswith("cuda") and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    return mapping[dtype]


def load_model(
    model: str = "nano",
    device: str | None = None,
    dtype: str = "auto",
    deterministic: bool = False,
) -> tuple[Any, Any, str]:
    """Load the processor and speech seq2seq model, returning (model, processor, device)."""
    import transformers
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    model_id = resolve_model_id(model)
    resolved_device = _resolve_device(torch, device)
    torch_dtype = _resolve_dtype(torch, dtype, resolved_device)

    processor = AutoProcessor.from_pretrained(model_id)
    if deterministic and getattr(processor, "feature_extractor", None) is not None:
        processor.feature_extractor.dither = 0.0

    major = int(transformers.__version__.split(".", 1)[0])
    load_kwargs = {"dtype": torch_dtype} if major >= 5 else {"torch_dtype": torch_dtype}
    model_obj = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, **load_kwargs)
    model_obj.to(resolved_device)
    model_obj.eval()
    return model_obj, processor, resolved_device


def _alignment_to_cpu(out: Any) -> Any:
    alignment = getattr(out, "alignment_logits", None)
    if alignment is not None:
        wt = getattr(alignment, "word_timestamp_logits", None)
        wb = getattr(alignment, "word_boundary_logits", None)
        return SimpleNamespace(
            word_timestamp_logits=wt.detach().float().cpu() if wt is not None else None,
            word_boundary_logits=wb.detach().float().cpu() if wb is not None else None,
        )
    wt = getattr(out, "word_timestamp_logits", None)
    wb = getattr(out, "word_boundary_logits", None)
    return SimpleNamespace(
        word_timestamp_logits=wt.detach().float().cpu() if wt is not None else None,
        word_boundary_logits=wb.detach().float().cpu() if wb is not None else None,
    )


def transcribe_audio(
    model: Any,
    processor: Any,
    wav: np.ndarray,
    *,
    model_id: str = "",
    mode: str = "verbatim",
    timestamps: bool = True,
    language: str = "ja",
    device: str | None = None,
    max_new_tokens: int | None = None,
) -> TranscriptionResult:
    """Transcribe a 16 kHz mono waveform, optionally with native word timestamps."""
    started = time.perf_counter()
    audio = normalize_pcm(wav)
    if audio.size == 0:
        return TranscriptionResult(
            text="",
            words=[],
            duration_s=0.0,
            inference_s=0.0,
            model_id=model_id,
            mode=mode,
        )
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    duration_s = float(audio.shape[0]) / SAMPLE_RATE

    import torch

    inputs = processor.apply_transcription_request(
        audio, language=language, transcript_mode=mode
    )
    chunk_index = inputs.get("audio_chunk_index")
    attn_cpu = inputs["attention_mask"].clone()

    target_device = torch.device(
        device if device is not None else getattr(model, "device", "cpu")
    )
    model_dtype = getattr(model, "dtype", None)
    if model_dtype is None:
        model_dtype = next(model.parameters()).dtype
    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            if value.is_floating_point():
                moved[key] = value.to(device=target_device, dtype=model_dtype)
            else:
                moved[key] = value.to(target_device)
        else:
            moved[key] = value

    gen_kwargs: dict[str, Any] = {}
    if max_new_tokens is not None:
        gen_kwargs["max_new_tokens"] = max_new_tokens
        gen_kwargs["max_length"] = None
    if timestamps:
        gen_kwargs["return_alignment_logits"] = True

    with torch.inference_mode():
        out = model.generate(**moved, **gen_kwargs)

    sequences = getattr(out, "sequences", out)
    decoded = processor.decode(
        sequences, skip_special_tokens=True, audio_chunk_index=chunk_index
    )
    texts = [decoded] if isinstance(decoded, str) else list(decoded)
    text = texts[0] if texts else ""

    words: list[WordSegment] = []
    if timestamps:
        alignment = _alignment_to_cpu(out)
        if alignment is not None and alignment.word_timestamp_logits is not None:
            aligned_out = processor.align_word_timestamps(
                transcriptions=texts,
                alignment_logits=alignment,
                attention_mask=attn_cpu,
                language=language,
                audio_chunk_index=chunk_index,
            )
            if isinstance(aligned_out, dict):
                aligned = aligned_out
            elif isinstance(aligned_out, (list, tuple)):
                aligned = aligned_out[0] if aligned_out else {}
            else:
                aligned = {}
            prev_end = 0.0
            for chunk in aligned.get("chunks", []) if isinstance(aligned, dict) else []:
                word_text = str(chunk.get("text", "")).strip()
                if not word_text:
                    continue
                timestamp = chunk.get("timestamp")
                if timestamp is not None:
                    raw_start = timestamp[0] if len(timestamp) > 0 else None
                    raw_end = timestamp[1] if len(timestamp) > 1 else None
                else:
                    raw_start = chunk.get("start")
                    raw_end = chunk.get("end")
                if raw_start is None or raw_end is None:
                    continue
                start, end = float(raw_start), float(raw_end)
                if not math.isfinite(start) or not math.isfinite(end):
                    continue
                start = max(start, 0.0, prev_end)
                end = max(end, start)
                prev_end = end
                words.append(WordSegment(text=word_text, start=start, end=end))

    elapsed = time.perf_counter() - started
    resolved_id = model_id or getattr(getattr(model, "config", None), "_name_or_path", "")
    return TranscriptionResult(
        text=text,
        words=words,
        duration_s=duration_s,
        inference_s=elapsed,
        model_id=resolved_id,
        mode=mode,
    )


def transcribe_file(
    path: str | Path,
    model: str = "nano",
    *,
    mode: str = "verbatim",
    timestamps: bool = True,
    language: str = "ja",
    device: str | None = None,
    dtype: str = "auto",
    deterministic: bool = False,
    max_new_tokens: int | None = None,
) -> TranscriptionResult:
    """Load audio and model from a path/shorthand/ID and transcribe it."""
    resolved = resolve_model_id(model)
    model_obj, processor, resolved_device = load_model(
        model, device=device, dtype=dtype, deterministic=deterministic
    )
    wav = load_audio(path)
    return transcribe_audio(
        model_obj,
        processor,
        wav,
        model_id=resolved,
        mode=mode,
        timestamps=timestamps,
        language=language,
        device=resolved_device,
        max_new_tokens=max_new_tokens,
    )
