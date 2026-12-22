"""Command-line interface: hkomi-transcribe AUDIO [options]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .subtitles import export_subtitles, format_json
from .transcribe import (
    load_audio,
    load_model,
    resolve_model_id,
    transcribe_audio,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hkomi-transcribe",
        description="Transcribe Japanese audio with hKomi Nano JA / Pico JA and export subtitles.",
    )
    parser.add_argument("audio", help="Path to a 16 kHz mono audio file (other rates are resampled).")
    parser.add_argument(
        "--model",
        default="nano",
        help="nano, pico, a Hugging Face repo ID, or a local model path (default: nano).",
    )
    parser.add_argument(
        "--mode",
        choices=["verbatim", "clean"],
        default="verbatim",
        help="Transcript style (default: verbatim).",
    )
    parser.add_argument(
        "--format",
        choices=["txt", "srt", "vtt", "ass", "json"],
        default="txt",
        help="Output format (default: txt).",
    )
    parser.add_argument("-o", "--output", help="Write output to a file instead of stdout.")
    parser.add_argument(
        "--no-timestamps",
        action="store_true",
        help="Skip word-timestamp alignment for --format json (txt never runs alignment; srt/vtt/ass always require it).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "mps", "cpu"],
        default="auto",
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="Model dtype (default: auto).",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Disable feature-extractor dithering.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=24,
        help="Maximum characters per subtitle cue (default: 24).",
    )
    parser.add_argument(
        "--no-karaoke",
        action="store_true",
        help="Disable ASS word-level karaoke tags for --format ass.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    device = None if args.device == "auto" else args.device
    wav = load_audio(args.audio)
    model_obj, processor, resolved_device = load_model(
        args.model,
        device=device,
        dtype=args.dtype,
        deterministic=args.deterministic,
    )
    model_id = resolve_model_id(args.model)
    timestamps = (args.format in {"srt", "vtt", "ass"}) or (
        args.format == "json" and not args.no_timestamps
    )

    result = transcribe_audio(
        model_obj,
        processor,
        wav,
        model_id=model_id,
        mode=args.mode,
        timestamps=timestamps,
        device=resolved_device,
    )

    if args.format == "txt":
        output = result.text + ("\n" if result.text and not result.text.endswith("\n") else "")
    elif args.format == "json":
        output = format_json(result) + "\n"
    elif args.format == "ass":
        output = export_subtitles(
            result,
            "ass",
            max_chars=args.max_chars,
            karaoke=not args.no_karaoke,
        )
    else:
        output = export_subtitles(result, args.format, max_chars=args.max_chars)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)

    xrt = result.duration_s / result.inference_s if result.inference_s > 0 else 0.0
    print(
        f"{result.model_id} | {result.duration_s:.2f}s | {result.inference_s:.2f}s | {xrt:.1f}xRT",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
