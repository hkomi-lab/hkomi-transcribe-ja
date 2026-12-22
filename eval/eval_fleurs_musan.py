#!/usr/bin/env python3
"""Evaluate FLEURS ja_jp (test) CER, throughput, optional MUSAN non-speech gate,
and optional native word-timestamp health checks.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for extra in (HERE, ROOT / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from eval_asr_ja_bench import (  # noqa: E402
    compute_jacer_metrics,
    transcribe_batch_sorted,
)
from metrics import compute_cer_breakdown, norm_ja  # noqa: E402

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff"}


def _audio_buffer(value: Any) -> np.ndarray:
    import io

    import soundfile as sf
    from hkomi_transcribe import load_audio, normalize_pcm
    from scipy.signal import resample_poly

    def decode_bytes(data: bytes) -> np.ndarray:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1) if wav.shape[1] > 1 else wav[:, 0]
        if mono.size > 0 and int(sr) != 16000:
            g = math.gcd(int(sr), 16000)
            mono = resample_poly(mono, 16000 // g, int(sr) // g)
        return np.ascontiguousarray(mono, dtype=np.float32)

    def decode_array(array: Any, sr: int) -> np.ndarray:
        arr = normalize_pcm(np.asarray(array))
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if arr.size > 0 and int(sr) != 16000:
            g = math.gcd(int(sr), 16000)
            arr = resample_poly(arr, 16000 // g, int(sr) // g)
        return np.ascontiguousarray(arr, dtype=np.float32)

    if isinstance(value, str):
        return load_audio(value)
    if isinstance(value, (bytes, bytearray)):
        return decode_bytes(bytes(value))
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return decode_bytes(bytes(value["bytes"]))
        if value.get("array") is not None:
            return decode_array(value["array"], int(value.get("sampling_rate") or 16000))
        if value.get("path"):
            return load_audio(value["path"])
    if hasattr(value, "get"):
        for key in ("bytes", "array", "path"):
            item = value.get(key)
            if item is not None:
                if key == "bytes":
                    return decode_bytes(bytes(item))
                if key == "array":
                    return decode_array(item, int(value.get("sampling_rate") or 16000))
                return load_audio(item)
    if getattr(value, "array", None) is not None:
        return decode_array(value.array, int(getattr(value, "sampling_rate", 16000) or 16000))
    if getattr(value, "path", None):
        return load_audio(value.path)
    raise ValueError("Unsupported audio value")


def load_fleurs(
    dataset_id: str,
    config: str,
    split: str,
    max_samples: int | None = None,
    *,
    revision: str = "refs/convert/parquet",
    limit: int | None = None,
) -> list[tuple[str, str, np.ndarray]]:
    from datasets import Audio, load_dataset

    if revision and "convert/parquet" in revision:
        ds = load_dataset(
            dataset_id,
            data_files={split: f"{config}/{split}/*.parquet"},
            split=split,
            revision=revision,
        )
    elif revision:
        ds = load_dataset(dataset_id, config, split=split, revision=revision)
    else:
        ds = load_dataset(dataset_id, config, split=split)
    if "audio" in ds.column_names:
        ds = ds.cast_column("audio", Audio(decode=False))

    effective_limit = limit if limit is not None else max_samples
    rows: list[tuple[str, str, np.ndarray]] = []
    for index, raw in enumerate(ds):
        if effective_limit is not None and index >= effective_limit:
            break
        row = dict(raw)
        reference = (
            row.get("raw_transcription")
            or row.get("transcription")
            or row.get("text")
            or ""
        )
        wav = _audio_buffer(row.get("audio"))
        rows.append((str(row.get("id", index)), str(reference), wav))
    return rows


def _subsample_evenly(paths: list[Path], limit: int) -> list[Path]:
    if limit > 0 and len(paths) > limit:
        step = len(paths) / float(limit)
        return [paths[int(i * step)] for i in range(limit)]
    return paths


def collect_musan_files(musan_dir: Path, limit: int) -> list[Path]:
    if not musan_dir.exists():
        return []
    if musan_dir.is_file():
        return [musan_dir]

    def _is_non_speech(path: Path) -> bool:
        rel_parts = [p.lower() for p in path.relative_to(musan_dir).parts[:-1]]
        return "speech" not in rel_parts

    noise_dir = musan_dir / "noise"
    music_dir = musan_dir / "music"
    if noise_dir.is_dir() and music_dir.is_dir() and limit >= 2:
        noise_files = sorted(
            p for p in noise_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        )
        music_files = sorted(
            p for p in music_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        )
        if noise_files and music_files:
            half = limit // 2
            return _subsample_evenly(noise_files, half) + _subsample_evenly(
                music_files, limit - half
            )

    files = sorted(
        path
        for path in musan_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS and _is_non_speech(path)
    )
    return _subsample_evenly(files, limit)


def evaluate_musan(
    model: Any,
    processor: Any,
    musan_dir: Path,
    *,
    limit: int,
    mode: str,
    device: str,
    batch_size: int,
    max_new_tokens: int | None,
    max_sec: float = 12.0,
) -> dict[str, Any]:
    from hkomi_transcribe import SAMPLE_RATE, load_audio

    files = collect_musan_files(musan_dir, limit)
    waveforms: list[np.ndarray] = []
    skipped = 0
    for path in files:
        try:
            wav = load_audio(path)
        except Exception:
            skipped += 1
            continue
        if max_sec > 0:
            wav = wav[: int(max_sec * SAMPLE_RATE)]
        if wav.size == 0:
            skipped += 1
            continue
        waveforms.append(wav)
    if not waveforms:
        raise RuntimeError(f"No readable audio clips found in {musan_dir}")

    hyps = transcribe_batch_sorted(
        model,
        processor,
        waveforms,
        language="ja",
        mode=mode,
        device=device,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
    )
    hallucinated_clips = 0
    hallucinated_chars = 0
    for text in hyps:
        normalized = norm_ja(text, strip_punct=True)
        if normalized:
            hallucinated_clips += 1
            hallucinated_chars += len(normalized)
    total_seconds = sum(len(w) for w in waveforms) / 16000.0
    minutes = total_seconds / 60.0 if total_seconds > 0 else 0.0
    return {
        "files_found": len(files),
        "clips": len(waveforms),
        "skipped": skipped,
        "hallucinated_clips": hallucinated_clips,
        "hallucinated_chars": hallucinated_chars,
        "audio_minutes": round(minutes, 3),
        "chars_per_min": round(hallucinated_chars / minutes, 2) if minutes > 0 else 0.0,
    }


def check_timestamps(
    model: Any,
    processor: Any,
    rows: list[tuple[str, str, np.ndarray]],
    *,
    count: int,
    mode: str,
    device: str,
    model_id: str = "",
) -> dict[str, Any]:
    import torch

    from hkomi_transcribe import normalize_pcm

    selected = rows[: max(count, 0)]
    clips_with_words = 0
    valid_utterances = 0
    total_words = 0
    zero_length = 0
    monotonic_violations = 0
    overlap_violations = 0
    unaligned_words = 0
    alignment_errors = 0
    non_finite_timestamps = 0
    in_bounds = True
    durations_ms: list[float] = []
    device_obj = torch.device(device)
    model_dtype = getattr(model, "dtype", None)
    if model_dtype is None:
        model_dtype = next(model.parameters()).dtype

    for _, _, wav in selected:
        audio = normalize_pcm(wav)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        duration_s = len(audio) / 16000.0
        inputs = processor.apply_transcription_request(
            audio, language="ja", transcript_mode=mode
        )
        chunk_index = inputs.get("audio_chunk_index")
        attn_cpu = inputs["attention_mask"].clone()
        moved: dict[str, Any] = {}
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                if value.is_floating_point():
                    moved[key] = value.to(device=device_obj, dtype=model_dtype)
                else:
                    moved[key] = value.to(device_obj)
            else:
                moved[key] = value
        with torch.inference_mode():
            out = model.generate(**moved, return_alignment_logits=True)
        sequences = getattr(out, "sequences", out)
        decoded = processor.decode(
            sequences, skip_special_tokens=True, audio_chunk_index=chunk_index
        )
        texts = [decoded] if isinstance(decoded, str) else list(decoded)
        if not texts:
            texts = [""]

        alignment = getattr(out, "alignment_logits", None)
        wt = (
            getattr(alignment, "word_timestamp_logits", None)
            if alignment is not None
            else getattr(out, "word_timestamp_logits", None)
        )
        wb = (
            getattr(alignment, "word_boundary_logits", None)
            if alignment is not None
            else getattr(out, "word_boundary_logits", None)
        )
        if wt is None:
            alignment_errors += 1
            continue
        align_obj = SimpleNamespace(
            word_timestamp_logits=wt.detach().cpu(),
            word_boundary_logits=wb.detach().cpu() if wb is not None else None,
        )
        aligned_out = processor.align_word_timestamps(
            transcriptions=texts,
            alignment_logits=align_obj,
            attention_mask=attn_cpu,
            language="ja",
            audio_chunk_index=chunk_index,
        )
        if isinstance(aligned_out, dict):
            item = aligned_out
        elif isinstance(aligned_out, (list, tuple)):
            item = aligned_out[0] if aligned_out else {}
        else:
            item = {}

        utterance_valid = True
        if bool(item.get("alignment_error")):
            alignment_errors += 1
            utterance_valid = False
        unaligned = item.get("unaligned_words", [])
        if unaligned:
            unaligned_words += len(unaligned)
            utterance_valid = False
        chunks = item.get("chunks", [])
        if chunks:
            clips_with_words += 1
        else:
            utterance_valid = False

        prev_start: float | None = None
        prev_end: float | None = None
        for chunk in chunks:
            total_words += 1
            timestamp = chunk.get("timestamp")
            if timestamp is None or len(timestamp) < 2:
                non_finite_timestamps += 1
                utterance_valid = False
                continue
            raw_start, raw_end = timestamp[0], timestamp[1]
            if raw_start is None or raw_end is None:
                non_finite_timestamps += 1
                utterance_valid = False
                continue
            start = float(raw_start)
            end = float(raw_end)
            if not math.isfinite(start) or not math.isfinite(end):
                non_finite_timestamps += 1
                utterance_valid = False
                continue
            if start > end:
                monotonic_violations += 1
                utterance_valid = False
            if prev_start is not None and (
                start < prev_start or (prev_end is not None and end < prev_end)
            ):
                monotonic_violations += 1
                utterance_valid = False
            if prev_end is not None and start < prev_end - 1e-6:
                overlap_violations += 1
                utterance_valid = False
            if start < -1e-6 or end > duration_s + 0.05:
                in_bounds = False
                utterance_valid = False
            if end - start <= 1e-6:
                zero_length += 1
            durations_ms.append((end - start) * 1000.0)
            prev_start = start
            prev_end = end

        if utterance_valid:
            valid_utterances += 1

    sorted_ms = sorted(durations_ms)
    p95_ms = (
        sorted_ms[min(len(sorted_ms) - 1, int(0.95 * (len(sorted_ms) - 1)))]
        if sorted_ms
        else 0.0
    )
    return {
        "clips_checked": len(selected),
        "clips_with_words": clips_with_words,
        "valid_utterances": valid_utterances,
        "total_words": total_words,
        "words": total_words,
        "zero_length_words": zero_length,
        "monotonic_violations": monotonic_violations,
        "overlap_violations": overlap_violations,
        "unaligned_words": unaligned_words,
        "alignment_errors": alignment_errors,
        "non_finite_timestamps": non_finite_timestamps,
        "monotonic": monotonic_violations == 0,
        "non_overlapping": overlap_violations == 0,
        "in_bounds": in_bounds,
        "mean_word_ms": round(sum(durations_ms) / len(durations_ms), 2) if durations_ms else 0.0,
        "p95_word_ms": round(p95_ms, 2),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="hKomi/hkomi-transcribe-nano-ja")
    parser.add_argument("--mode", choices=["verbatim", "clean"], default="clean")
    parser.add_argument("--dataset", default="google/fleurs")
    parser.add_argument("--config", default="ja_jp")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--revision",
        default="refs/convert/parquet",
        help="Dataset revision; parquet branch avoids fleurs.py on datasets>=4.0 (empty to omit).",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Positive limit on loaded clips.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--musan-dir", type=Path, default=None)
    parser.add_argument("--musan-clips", type=int, default=100)
    parser.add_argument(
        "--musan-max-sec",
        type=float,
        default=12.0,
        help="Cap each MUSAN clip to N seconds (<= 0 disables).",
    )
    parser.add_argument(
        "--musan-max-new-tokens",
        type=int,
        default=64,
        help="Max new tokens for MUSAN non-speech clips (default: 64).",
    )
    parser.add_argument(
        "--check-timestamps",
        type=int,
        default=0,
        metavar="N",
        help="Run native word-timestamp checks on the first N FLEURS clips.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write JSON summary to this path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = load_fleurs(
        args.dataset,
        args.config,
        args.split,
        args.max_samples,
        revision=args.revision,
        limit=args.limit,
    )

    import torch

    from hkomi_transcribe import load_model, resolve_model_id

    device_arg = None if args.device == "auto" else args.device
    model, processor, device = load_model(args.model, device=device_arg, dtype=args.dtype)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
    model_id = resolve_model_id(args.model)
    cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    started = time.perf_counter()
    hyps = transcribe_batch_sorted(
        model,
        processor,
        [row[2] for row in rows],
        language="ja",
        mode=args.mode,
        device=device,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    audio_seconds = sum(len(row[2]) for row in rows) / 16000.0
    xrt = audio_seconds / elapsed if elapsed > 0 else 0.0
    peak_vram = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if cuda else 0.0
    )

    refs = [row[1] for row in rows]
    breakdown = compute_cer_breakdown(refs, hyps)
    try:
        jacer_scores: dict[str, float] | None = compute_jacer_metrics(refs, hyps)
    except ImportError:
        jacer_scores = None

    print(
        f"[fleurs] n={len(rows)} hours={audio_seconds / 3600.0:.2f} NFKC={breakdown.cer:.2f} "
        f"xRT={xrt:.1f} peak_vram={peak_vram:.2f} GiB",
        file=sys.stderr,
    )

    musan_summary = None
    if args.musan_dir is not None:
        musan_summary = evaluate_musan(
            model,
            processor,
            args.musan_dir,
            limit=args.musan_clips,
            mode=args.mode,
            device=device,
            batch_size=args.batch_size,
            max_new_tokens=args.musan_max_new_tokens,
            max_sec=args.musan_max_sec,
        )
        print(
            f"[musan] hallucinated={musan_summary['hallucinated_clips']}/{musan_summary['clips']} "
            f"ch/m={musan_summary['chars_per_min']:.2f}",
            file=sys.stderr,
        )

    timestamp_summary = None
    if args.check_timestamps > 0:
        timestamp_summary = check_timestamps(
            model,
            processor,
            rows,
            count=args.check_timestamps,
            mode=args.mode,
            device=device,
            model_id=model_id,
        )
        print(
            f"[timestamps] clips={timestamp_summary['clips_checked']} "
            f"valid={timestamp_summary['valid_utterances']} words={timestamp_summary['total_words']} "
            f"monotonic_violations={timestamp_summary['monotonic_violations']} "
            f"overlap_violations={timestamp_summary['overlap_violations']} "
            f"unaligned={timestamp_summary['unaligned_words']} "
            f"alignment_errors={timestamp_summary['alignment_errors']} "
            f"non_finite={timestamp_summary['non_finite_timestamps']}",
            file=sys.stderr,
        )

    summary = {
        "model": model_id,
        "mode": args.mode,
        "dataset": args.dataset,
        "config": args.config,
        "split": args.split,
        "revision": args.revision,
        "device": device,
        "clips": len(rows),
        "audio_hours": round(audio_seconds / 3600.0, 4),
        "elapsed_s": round(elapsed, 3),
        "xrt": round(xrt, 1),
        "peak_vram_gib": round(peak_vram, 2),
        "nfkc_cer": round(breakdown.cer, 4),
        "nfkc_breakdown": {
            "sub_rate": round(breakdown.sub_rate, 4),
            "del_rate": round(breakdown.del_rate, 4),
            "ins_rate": round(breakdown.ins_rate, 4),
            "ref_chars": breakdown.ref_chars,
            "empty_hyps": breakdown.empty_hyps,
        },
        "jacer": jacer_scores,
        "musan": musan_summary,
        "timestamp_check": timestamp_summary,
    }

    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
