#!/usr/bin/env python3
"""Export SRT, WebVTT, and karaoke ASS from native word timestamps."""

import argparse
from pathlib import Path

from hkomi_transcribe import export_subtitles, transcribe_file

DEFAULT_SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "sample_ja.wav"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="?", default=str(DEFAULT_SAMPLE))
    parser.add_argument("--model", default="nano", help="nano, pico, or a Hub repo ID")
    parser.add_argument("--mode", choices=["verbatim", "clean"], default="verbatim")
    parser.add_argument("--out-dir", default="subtitles_out")
    args = parser.parse_args()

    result = transcribe_file(args.audio, args.model, mode=args.mode)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.audio).stem

    for fmt in ("srt", "vtt", "ass"):
        path = out_dir / f"{stem}.{fmt}"
        path.write_text(export_subtitles(result, fmt), encoding="utf-8")
        print(f"wrote {path}")

    xrt = result.duration_s / result.inference_s if result.inference_s > 0 else 0.0
    print(f"model: {result.model_id} | audio: {result.duration_s:.2f}s | {xrt:.1f}xRT")
    print(result.text)


if __name__ == "__main__":
    main()
