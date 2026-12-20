#!/usr/bin/env python3
"""Evaluate a Japanese ASR model on asr-ja-bench v1.1.

Loads a rebuilt local JSONL directory (``--bench-dir``) or an online Hub
dataset (``--hf-dataset``) and reports per-subset CER, published-hour and
measured-hour weighted CER, and throughput.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for extra in (HERE, ROOT / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from metrics import compute_cer_breakdown  # noqa: E402

SUBSETS = ("fleurs", "jsut", "jvnv", "tedxjp10k", "speech-bsd")
PUBLISHED_HOURS = {
    "fleurs": 2.36,
    "jsut": 6.78,
    "jvnv": 3.33,
    "tedxjp10k": 8.21,
    "speech-bsd": 2.70,
}
SUBSET_FILES = {
    "fleurs": ("fleurs",),
    "jsut": ("jsut",),
    "jvnv": ("jvnv",),
    "tedxjp10k": ("tedxjp10k", "tedx"),
    "speech-bsd": ("speech-bsd", "speech_bsd", "speechbsd"),
}


def _model_device_dtype(model: Any) -> tuple[Any, Any]:
    import torch

    device = model.device if hasattr(model, "device") else torch.device("cpu")
    dtype = getattr(model, "dtype", None)
    if dtype is None:
        dtype = next(model.parameters()).dtype
    return device, dtype


def transcribe_batch_sorted(
    model: Any,
    processor: Any,
    waveforms: list[np.ndarray],
    *,
    language: str = "ja",
    mode: str = "verbatim",
    device: Any | None = None,
    batch_size: int = 16,
    max_new_tokens: int | None = None,
) -> list[str]:
    """Greedy batch decoding with batches length-sorted to minimise padding."""
    import torch

    from hkomi_transcribe import normalize_pcm

    if not waveforms:
        return []
    target_device = torch.device(device) if device is not None else _model_device_dtype(model)[0]
    _, model_dtype = _model_device_dtype(model)
    order = sorted(range(len(waveforms)), key=lambda i: len(waveforms[i]))
    results = [""] * len(waveforms)

    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        batch = [normalize_pcm(waveforms[i]) for i in indices]
        inputs = processor.apply_transcription_request(
            batch, language=language, transcript_mode=mode
        )
        chunk_index = inputs.get("audio_chunk_index")
        moved: dict[str, Any] = {}
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                if value.is_floating_point():
                    moved[key] = value.to(device=target_device, dtype=model_dtype)
                else:
                    moved[key] = value.to(target_device)
            else:
                moved[key] = value
        kwargs: dict[str, Any] = {"do_sample": False, "num_beams": 1}
        if max_new_tokens is not None:
            kwargs["max_new_tokens"] = max_new_tokens
        with torch.inference_mode():
            out = model.generate(**moved, **kwargs)
        sequences = getattr(out, "sequences", out)
        texts = processor.decode(
            sequences, skip_special_tokens=True, audio_chunk_index=chunk_index
        )
        if isinstance(texts, str):
            texts = [texts]
        for slot, sample_idx in enumerate(indices):
            results[sample_idx] = texts[slot] if slot < len(texts) else ""
    return results


def _extract_number(value: Any) -> float:
    if isinstance(value, dict):
        for key in ("cer", "value", "score"):
            if key in value:
                return float(value[key])
    for attr in ("cer", "value", "score"):
        if hasattr(value, attr):
            return float(getattr(value, attr))
    return float(value)


def compute_jacer_metrics(refs: list[str], hyps: list[str]) -> dict[str, float]:
    """Return jacer strict/flex/kana CER percentages."""
    import jacer

    raw = jacer.cer(refs, hyps, jacer.METRICS)
    if isinstance(raw, dict):
        items = list(raw.items())
    elif isinstance(raw, (list, tuple)):
        metrics_obj = jacer.METRICS
        if isinstance(metrics_obj, dict):
            keys = list(metrics_obj.keys())
        elif isinstance(metrics_obj, (list, tuple)):
            keys = [k if isinstance(k, str) else str(getattr(k, "name", k)) for k in metrics_obj]
        else:
            keys = ["strict", "flex", "kana"]
        items = list(zip(keys, raw))
    else:
        items = [("strict", raw)]

    scores: dict[str, float] = {}
    for key, value in items:
        name = str(key).lower()
        matched = next((m for m in ("strict", "flex", "kana") if m in name), name)
        scores[matched] = round(_extract_number(value) * 100.0, 4)
    return scores


def _audio_from_hf(value: Any) -> np.ndarray:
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
    raise ValueError("Unsupported audio value in benchmark row")


def _row_from_dict(row: dict[str, Any], source: Path | None) -> dict[str, Any] | None:
    text = row.get("text") or row.get("transcript") or row.get("reference")
    audio = row.get("audio") or row.get("audio_path") or row.get("path")
    if text is None or audio is None:
        return None
    if source is not None and isinstance(audio, str):
        candidates = [Path(audio)] if Path(audio).is_absolute() else [
            source.parent / audio,
            source.parent.parent / audio,
        ]
        for candidate in candidates:
            if candidate.exists():
                audio = str(candidate)
                break
        else:
            raise FileNotFoundError(f"Audio file not found: {candidates[0]}")
    return {
        "id": str(row.get("id", "")),
        "text": str(text),
        "audio": audio,
        "duration": row.get("duration"),
    }


def _find_jsonl(directory: Path, subset: str) -> Path | None:
    for stem in SUBSET_FILES[subset]:
        candidates = [
            directory / f"{stem}.jsonl",
            directory / "data" / stem / "samples.jsonl",
            directory / stem / "samples.jsonl",
        ]
        for path in candidates:
            if path.is_file():
                return path
    for stem in SUBSET_FILES[subset]:
        for path in sorted(directory.rglob(f"{stem}.jsonl")):
            if path.name != "excluded.jsonl":
                return path
    return None


def load_bench_dir(bench_dir: Path, subsets: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    loaded: dict[str, list[dict[str, Any]]] = {}
    for subset in subsets:
        path = _find_jsonl(bench_dir, subset)
        if path is None:
            raise FileNotFoundError(
                f"Could not find a {subset} JSONL file under {bench_dir}. "
                "Rebuild asr-ja-bench v1.1 so it writes <subset>.jsonl with audio/text fields."
            )
        rows: list[dict[str, Any]] = []
        missing_schema = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parsed = _row_from_dict(json.loads(line), path)
            if parsed is None:
                missing_schema += 1
            else:
                rows.append(parsed)
        if not rows:
            raise RuntimeError(
                f"{path} has no rows with both 'text' and 'audio' fields "
                f"({missing_schema} rows lacked them). Rebuild the benchmark from upstream audio first."
            )
        loaded[subset] = rows
    return loaded


def load_bench_hf(
    dataset: str, revision: str, subsets: tuple[str, ...]
) -> dict[str, list[dict[str, Any]]]:
    from datasets import Audio, load_dataset

    loaded: dict[str, list[dict[str, Any]]] = {}
    for subset in subsets:
        ds = load_dataset(dataset, subset, split="test", revision=revision)
        if "audio" in ds.column_names:
            ds = ds.cast_column("audio", Audio(decode=False))
        rows: list[dict[str, Any]] = []
        missing_schema = 0
        for raw in ds:
            row = dict(raw)
            if isinstance(row.get("audio"), dict) and row["audio"].get("array") is not None:
                row["audio"] = {
                    "array": row["audio"]["array"],
                    "sampling_rate": row["audio"].get("sampling_rate", 16000),
                }
            parsed = _row_from_dict(row, None)
            if parsed is None:
                missing_schema += 1
            else:
                rows.append(parsed)
        if not rows:
            raise RuntimeError(
                f"{dataset} ({subset}, split=test, revision={revision}) has no audio/text rows "
                f"({missing_schema} rows lacked them). The public asr-ja-bench repo stores sample "
                "IDs and transcript hashes only; rebuild its audio/transcripts with rebuild.py and "
                "pass --bench-dir, or point --hf-dataset at a Hub dataset with audio/text columns."
            )
        loaded[subset] = rows
    return loaded


def _weighted(values: dict[str, float], weights: dict[str, float]) -> float | None:
    keys = [subset for subset in values if subset in weights and values[subset] is not None]
    if not keys:
        return None
    total_w = sum(weights[subset] for subset in keys)
    if total_w <= 0:
        return None
    return sum(values[subset] * weights[subset] for subset in keys) / total_w


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="hKomi/hkomi-transcribe-nano-ja")
    parser.add_argument("--mode", choices=["verbatim", "clean"], default="verbatim")
    parser.add_argument("--bench-dir", type=Path, default=None, help="Directory with rebuilt <subset>.jsonl files.")
    parser.add_argument(
        "--hf-dataset",
        default="third-intelligence/asr-ja-bench",
        help="Hub dataset to load when --bench-dir is omitted.",
    )
    parser.add_argument("--revision", default="v1.1", help="Hub dataset revision (default: v1.1).")
    parser.add_argument("--subsets", default=",".join(SUBSETS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--output", type=Path, default=None, help="Write JSON summary to this path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    subsets = tuple(s.strip() for s in args.subsets.split(",") if s.strip())
    unknown = [s for s in subsets if s not in SUBSETS]
    if unknown:
        raise SystemExit(f"Unknown subset(s): {', '.join(unknown)}")

    if args.bench_dir is not None:
        data = load_bench_dir(args.bench_dir, subsets)
    else:
        data = load_bench_hf(args.hf_dataset, args.revision, subsets)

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

    per_subset: dict[str, dict[str, Any]] = {}
    measured_hours: dict[str, float] = {}
    total_clips = 0
    total_audio_s = 0.0
    total_inference_s = 0.0

    for subset in subsets:
        rows = data[subset]
        waveforms: list[np.ndarray] = []
        refs: list[str] = []
        skipped_audio = 0
        first_error: str | None = None
        for row in rows:
            try:
                wav = _audio_from_hf(row["audio"])
            except Exception as exc:  # missing/unreadable upstream audio
                skipped_audio += 1
                first_error = first_error or f"{row.get('id', '?')}: {exc}"
                continue
            waveforms.append(wav)
            refs.append(row["text"])

        if not waveforms:
            print(f"[{subset}] no readable audio ({skipped_audio} skipped)", file=sys.stderr)
            continue

        if cuda:
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        hyps = transcribe_batch_sorted(
            model,
            processor,
            waveforms,
            language="ja",
            mode=args.mode,
            device=device,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        subset_seconds = sum(len(w) for w in waveforms) / 16000.0
        total_clips += len(waveforms)
        total_audio_s += subset_seconds
        total_inference_s += elapsed
        measured_hours[subset] = subset_seconds / 3600.0

        breakdown = compute_cer_breakdown(refs, hyps)
        try:
            jacer_scores: dict[str, float] | None = compute_jacer_metrics(refs, hyps)
        except ImportError:
            jacer_scores = None

        per_subset[subset] = {
            "total_rows": len(rows),
            "evaluated": len(waveforms),
            "skipped_audio": skipped_audio,
            "first_audio_error": first_error,
            "hours": round(measured_hours[subset], 4),
            "nfkc_cer": round(breakdown.cer, 4),
            "nfkc_breakdown": {
                "sub_rate": round(breakdown.sub_rate, 4),
                "del_rate": round(breakdown.del_rate, 4),
                "ins_rate": round(breakdown.ins_rate, 4),
                "ref_chars": breakdown.ref_chars,
                "empty_hyps": breakdown.empty_hyps,
            },
            "jacer": jacer_scores,
        }
        jacer_text = (
            " ".join(f"{k}={v:.2f}%" for k, v in jacer_scores.items()) if jacer_scores else "jacer=n/a"
        )
        print(
            f"[{subset}] n={len(waveforms)}/{len(rows)} hours={measured_hours[subset]:.2f} "
            f"NFKC={breakdown.cer:.2f} {jacer_text} xRT={subset_seconds / max(elapsed, 1e-9):.1f}",
            file=sys.stderr,
        )

    def metric_values(metric: str) -> dict[str, float]:
        values: dict[str, float] = {}
        for subset in subsets:
            if subset not in per_subset:
                continue
            if metric == "nfkc_cer":
                values[subset] = per_subset[subset]["nfkc_cer"]
            else:
                jacer_scores = per_subset[subset].get("jacer") or {}
                if metric in jacer_scores:
                    values[subset] = jacer_scores[metric]
        return values

    pub_weights = {subset: PUBLISHED_HOURS[subset] for subset in subsets}
    weighted_metrics: dict[str, dict[str, float | None]] = {
        "pub_weights": {},
        "measured_weighted": {},
    }
    for metric in ("nfkc_cer", "strict", "flex", "kana"):
        values = metric_values(metric)
        if not values:
            continue
        pub_value = _weighted(values, pub_weights)
        weighted_metrics["pub_weights"][metric] = (
            round(pub_value, 4) if pub_value is not None else None
        )
        if len(values) == len([s for s in subsets if s in per_subset]):
            measured = _weighted(values, measured_hours)
            weighted_metrics["measured_weighted"][metric] = (
                round(measured, 4) if measured is not None else None
            )

    peak_vram = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if cuda else 0.0
    )
    summary = {
        "model": model_id,
        "mode": args.mode,
        "device": device,
        "benchmark": "asr-ja-bench v1.1",
        "bench_dir": str(args.bench_dir) if args.bench_dir is not None else None,
        "hf_dataset": args.hf_dataset if args.bench_dir is None else None,
        "revision": args.revision,
        "batch_size": args.batch_size,
        "subsets": per_subset,
        "published_hours": {s: PUBLISHED_HOURS[s] for s in subsets},
        "measured_hours": {s: round(measured_hours[s], 4) for s in measured_hours},
        "pub_weights": weighted_metrics["pub_weights"],
        "measured_weighted": {
            **weighted_metrics["measured_weighted"],
            "hours": round(total_audio_s / 3600.0, 4),
        },
        "total_audio_hours": round(total_audio_s / 3600.0, 4),
        "peak_vram_gib": round(peak_vram, 2),
        "inference_s": round(total_inference_s, 3),
        "speed_xrt": round(total_audio_s / total_inference_s, 1) if total_inference_s > 0 else 0.0,
        "clips": total_clips,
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
