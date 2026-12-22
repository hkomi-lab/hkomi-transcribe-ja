#!/usr/bin/env python3
"""Minimal Transformers quickstart for hKomi Nano JA / Pico JA."""

import argparse
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

DEFAULT_MODEL = "hKomi/hkomi-transcribe-nano-ja"
DEFAULT_SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "sample_ja.wav"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="?", default=str(DEFAULT_SAMPLE))
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Hugging Face repo ID or local checkpoint path.",
    )
    args = parser.parse_args()

    wav, sr = sf.read(args.audio, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != 16000:
        raise SystemExit(f"Expected 16 kHz audio, got {sr} Hz")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=dtype).to(device).eval()

    for mode in ("verbatim", "clean"):
        inputs = processor.apply_transcription_request(wav, language="ja", transcript_mode=mode)
        chunk_index = inputs.get("audio_chunk_index")
        moved = {
            k: (v.to(device=device, dtype=model.dtype) if v.is_floating_point() else v.to(device))
            if isinstance(v, torch.Tensor)
            else v
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            out = model.generate(**moved)
        sequences = getattr(out, "sequences", out)
        decoded = processor.decode(
            sequences, skip_special_tokens=True, audio_chunk_index=chunk_index
        )
        text = decoded if isinstance(decoded, str) else decoded[0]
        print(f"[{mode}] {text}")


if __name__ == "__main__":
    main()
