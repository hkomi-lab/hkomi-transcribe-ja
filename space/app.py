"""hKomi Transcribe JA Gradio Space: Nano JA & Pico JA with native word timestamps."""

from __future__ import annotations

import functools
import json
import math
import shutil
import tempfile
import time
from types import SimpleNamespace
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np

MODELS = {
    "Nano JA (456M — highest accuracy)": "hKomi/hkomi-transcribe-nano-ja",
    "Pico JA (281M — fastest / smallest)": "hKomi/hkomi-transcribe-pico-ja",
}
DEFAULT_MODEL = next(iter(MODELS))
SAMPLE_RATE = 16000
SENTENCE_END = "。！？!?"

try:
    import spaces
except ImportError:
    spaces = None


def _gpu(fn):
    if spaces is None:
        return fn
    return spaces.GPU(duration=120)(fn)


def _safe_seconds(value: Any) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return 0.0
    return seconds if math.isfinite(seconds) else 0.0


def normalize_pcm(wav: np.ndarray) -> np.ndarray:
    """Convert signed/unsigned PCM or float audio to float32 in [-1.0, 1.0]."""
    arr = np.asarray(wav)
    if arr.dtype.kind == "f":
        out = np.nan_to_num(arr.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
        return np.ascontiguousarray(np.clip(out, -1.0, 1.0))
    if arr.dtype.kind == "u":
        mid = (float(np.iinfo(arr.dtype).max) + 1.0) / 2.0
        out = (arr.astype(np.float32) - mid) / mid
    elif arr.dtype.kind == "i":
        out = arr.astype(np.float32) / float(-np.iinfo(arr.dtype).min)
    else:
        out = arr.astype(np.float32)
    return np.ascontiguousarray(np.clip(out, -1.0, 1.0))


def load_audio(source: Any, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load Gradio audio (numpy tuple or file path) as 16 kHz mono float32."""
    import soundfile as sf
    from scipy.signal import resample_poly

    if isinstance(source, tuple):
        sr, raw = source
        wav = normalize_pcm(np.asarray(raw))
    else:
        try:
            raw, sr = sf.read(str(source), dtype="float32", always_2d=True)
        except Exception as exc:
            raise gr.Error(f"Could not decode audio file: {exc}") from exc
        wav = normalize_pcm(raw)
    if wav.size == 0:
        return np.ascontiguousarray(np.zeros((0,), dtype=np.float32))
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    sr = int(sr)
    if sr <= 0:
        raise gr.Error(f"Invalid audio sample rate: {sr}")
    if wav.size > 0 and sr != target_sr:
        g = math.gcd(sr, target_sr)
        wav = resample_poly(wav, target_sr // g, sr // g)
    return np.ascontiguousarray(wav, dtype=np.float32)


@functools.lru_cache(maxsize=2)
def load_model(model_id: str):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    else:
        mps = getattr(torch.backends, "mps", None)
        device = "mps" if mps is not None and mps.is_available() else "cpu"
        dtype = torch.float32
    processor = AutoProcessor.from_pretrained(model_id)
    if getattr(processor, "feature_extractor", None) is not None:
        processor.feature_extractor.dither = 0.0
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return model, processor, device


def _to_cpu_alignment(out: Any) -> Any:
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
    return SimpleNamespace(
        word_timestamp_logits=wt.detach().float().cpu() if wt is not None else None,
        word_boundary_logits=wb.detach().float().cpu() if wb is not None else None,
    )


def group_cues(
    words: list[dict[str, Any]],
    *,
    max_chars: int = 24,
    max_duration: float = 5.0,
    pause_gap: float = 0.6,
):
    if not words:
        return []
    cues: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    chars = 0
    for word in words:
        if not current:
            current = [word]
            chars = len(word["text"])
            continue
        prev = current[-1]
        if (
            word["start"] - prev["end"] >= pause_gap
            or (prev["text"] and prev["text"][-1] in SENTENCE_END)
            or chars + len(word["text"]) > max_chars
            or word["end"] - current[0]["start"] > max_duration
        ):
            cues.append(current)
            current = [word]
            chars = len(word["text"])
        else:
            current.append(word)
            chars += len(word["text"])
    if current:
        cues.append(current)
    return cues


def _resolve_cues(
    words: list[dict[str, Any]],
    text: str,
    duration_s: float,
    *,
    max_chars: int = 24,
    max_duration: float = 5.0,
    pause_gap: float = 0.6,
):
    if words:
        cues = [
            cue
            for cue in group_cues(
                words,
                max_chars=max_chars,
                max_duration=max_duration,
                pause_gap=pause_gap,
            )
            if "".join(w["text"] for w in cue).strip()
        ]
        if cues:
            return cues
    clean = (text or "").strip()
    if not clean:
        return []
    return [[{"text": clean, "start": 0.0, "end": max(_safe_seconds(duration_s), 0.01)}]]


def _clock(seconds: float, separator: str) -> str:
    ms = max(0, int(round(_safe_seconds(seconds) * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{separator}{ms:03d}"


def _ass_time_cs(cs: int) -> str:
    cs = max(0, int(round(_safe_seconds(cs))))
    h, rem = divmod(cs, 360_000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def _ass_time(seconds: float) -> str:
    return _ass_time_cs(int(round(_safe_seconds(seconds) * 100)))


def _ass_escape(text: str) -> str:
    escaped = text.replace("\r\n", "\n").replace("\r", "\n")
    escaped = escaped.replace("\\", "\\\u2060")
    escaped = escaped.replace("{", r"\{").replace("}", r"\}")
    return escaped.replace("\n", r"\N")


def format_srt(
    words: list[dict[str, Any]],
    text: str,
    duration_s: float,
    *,
    max_chars: int = 24,
    max_duration: float = 5.0,
    pause_gap: float = 0.6,
) -> str:
    blocks: list[str] = []
    cues = _resolve_cues(
        words,
        text,
        duration_s,
        max_chars=max_chars,
        max_duration=max_duration,
        pause_gap=pause_gap,
    )
    prev_end_ms = 0
    for cue in cues:
        cue_text = "".join(w["text"] for w in cue).strip()
        if not cue_text:
            continue
        start_ms = max(prev_end_ms, int(round(max(0.0, _safe_seconds(cue[0]["start"])) * 1000)))
        end_ms = max(start_ms + 10, int(round(max(0.0, _safe_seconds(cue[-1]["end"])) * 1000)))
        prev_end_ms = end_ms
        start = _clock(start_ms / 1000.0, ",")
        end = _clock(end_ms / 1000.0, ",")
        blocks.append(f"{len(blocks) + 1}\n{start} --> {end}\n{cue_text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def format_vtt(
    words: list[dict[str, Any]],
    text: str,
    duration_s: float,
    *,
    max_chars: int = 24,
    max_duration: float = 5.0,
    pause_gap: float = 0.6,
) -> str:
    blocks: list[str] = []
    cues = _resolve_cues(
        words,
        text,
        duration_s,
        max_chars=max_chars,
        max_duration=max_duration,
        pause_gap=pause_gap,
    )
    prev_end_ms = 0
    for cue in cues:
        cue_text = "".join(w["text"] for w in cue).strip()
        if not cue_text:
            continue
        start_ms = max(prev_end_ms, int(round(max(0.0, _safe_seconds(cue[0]["start"])) * 1000)))
        end_ms = max(start_ms + 10, int(round(max(0.0, _safe_seconds(cue[-1]["end"])) * 1000)))
        prev_end_ms = end_ms
        start = _clock(start_ms / 1000.0, ".")
        end = _clock(end_ms / 1000.0, ".")
        blocks.append(f"{start} --> {end}\n{cue_text}")
    body = "\n\n".join(blocks)
    return "WEBVTT\n\n" + body + ("\n" if body else "")


def format_ass(
    words: list[dict[str, Any]],
    text: str,
    duration_s: float,
    *,
    max_chars: int = 24,
    max_duration: float = 5.0,
    pause_gap: float = 0.6,
    karaoke: bool = True,
    font_name: str = "Noto Sans CJK JP",
) -> str:
    """Render an ASS v4.00+ script with word-level karaoke."""
    safe_font = font_name.replace(",", " ")
    lines = [
        "[Script Info]",
        "Title: hKomi Transcribe",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{safe_font},54,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,3,1,2,40,40,50,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    cues = _resolve_cues(
        words,
        text,
        duration_s,
        max_chars=max_chars,
        max_duration=max_duration,
        pause_gap=pause_gap,
    )
    prev_cue_end_cs = 0
    for cue in cues:
        plain_text = "".join(w["text"] for w in cue).strip()
        if not plain_text:
            continue
        has_words = bool(words) and len(cue) > 0
        cue_start_s = max(0.0, _safe_seconds(cue[0]["start"]))
        cue_start_cs = max(prev_cue_end_cs, int(round(cue_start_s * 100)))
        if karaoke and has_words:
            cursor_cs = cue_start_cs
            parts: list[str] = []
            for word in cue:
                w_start_s = max(0.0, _safe_seconds(word["start"]))
                w_end_s = max(0.0, _safe_seconds(word["end"]))
                w_start_cs = max(cursor_cs, int(round(w_start_s * 100)))
                gap_cs = w_start_cs - cursor_cs
                if gap_cs > 0:
                    parts.append(f"{{\\k{gap_cs}}}")
                w_end_cs = max(w_start_cs + 1, int(round(w_end_s * 100)))
                dur_cs = w_end_cs - w_start_cs
                parts.append(f"{{\\k{dur_cs}}}{_ass_escape(word['text'])}")
                cursor_cs = w_end_cs
            cue_end_cs = max(
                cursor_cs,
                int(round(max(0.0, _safe_seconds(cue[-1]["end"])) * 100)),
                cue_start_cs + 1,
            )
            body = "".join(parts)
        else:
            body = _ass_escape(plain_text)
            cue_end_cs = max(
                int(round(max(0.0, _safe_seconds(cue[-1]["end"])) * 100)),
                cue_start_cs + 1,
            )
        if not body:
            continue
        prev_cue_end_cs = cue_end_cs
        lines.append(
            f"Dialogue: 0,{_ass_time_cs(cue_start_cs)},{_ass_time_cs(cue_end_cs)},Default,,0,0,0,,{body}"
        )
    return "\n".join(lines) + "\n"


def format_json(
    model_id: str,
    mode: str,
    text: str,
    words: list[dict[str, Any]],
    duration_s: float,
    elapsed_s: float,
) -> str:
    safe_dur = max(0.0, _safe_seconds(duration_s))
    safe_elapsed = max(0.0, _safe_seconds(elapsed_s))
    raw_rtf = safe_dur / safe_elapsed if safe_elapsed > 0 else 0.0
    payload = {
        "model": model_id,
        "mode": mode,
        "duration_s": round(safe_dur, 3),
        "inference_s": round(safe_elapsed, 3),
        "rtf_x": round(_safe_seconds(raw_rtf), 2),
        "text": text,
        "words": [
            {
                "text": word["text"],
                "start": round(max(0.0, _safe_seconds(word["start"])), 3),
                "end": round(max(0.0, _safe_seconds(word["end"])), 3),
            }
            for word in words
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)


def _cleanup_old_exports(max_keep: int = 20) -> None:
    tmp_root = Path(tempfile.gettempdir())
    scored: list[tuple[float, Path]] = []
    for path in tmp_root.glob("hkomi-transcribe-*"):
        try:
            if path.is_dir():
                scored.append((path.stat().st_mtime, path))
        except OSError:
            continue
    scored.sort(key=lambda item: item[0], reverse=True)
    for _, old in scored[max_keep:]:
        shutil.rmtree(old, ignore_errors=True)


@_gpu
def transcribe_ui(audio_input: Any, model_label: str, mode: str, timestamps: bool):
    if audio_input is None:
        raise gr.Error("Please provide or record Japanese audio.")
    import torch

    model_id = MODELS.get(model_label)
    if model_id is None:
        raise gr.Error(f"Unknown model selection: {model_label}")
    model, processor, device = load_model(model_id)
    wav = load_audio(audio_input)
    if len(wav) == 0:
        raise gr.Error("Audio is empty.")
    duration_s = float(len(wav)) / SAMPLE_RATE
    started = time.perf_counter()

    inputs = processor.apply_transcription_request(wav, language="ja", transcript_mode=mode)
    chunk_index = inputs.get("audio_chunk_index")
    attn_cpu = inputs["attention_mask"].clone()
    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            if value.is_floating_point():
                moved[key] = value.to(device=device, dtype=model.dtype)
            else:
                moved[key] = value.to(device)
        else:
            moved[key] = value
    gen_kwargs: dict[str, Any] = {"return_alignment_logits": True} if timestamps else {}
    with torch.inference_mode():
        out = model.generate(**moved, **gen_kwargs)
    sequences = getattr(out, "sequences", out)
    decoded = processor.decode(
        sequences, skip_special_tokens=True, audio_chunk_index=chunk_index
    )
    texts = [decoded] if isinstance(decoded, str) else list(decoded)
    text = texts[0] if texts else ""

    words: list[dict[str, Any]] = []
    if timestamps:
        alignment = _to_cpu_alignment(out)
        if alignment is not None and alignment.word_timestamp_logits is not None:
            aligned_out = processor.align_word_timestamps(
                transcriptions=texts,
                alignment_logits=alignment,
                attention_mask=attn_cpu,
                language="ja",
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
                word = str(chunk.get("text", "")).strip()
                if not word:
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
                words.append({"text": word, "start": start, "end": end})

    elapsed = time.perf_counter() - started
    xrt = duration_s / elapsed if elapsed > 0 else 0.0

    lines = [
        f"model: {model_id}",
        f"mode: {mode} | audio: {duration_s:.2f}s | elapsed: {elapsed:.2f}s | {xrt:.1f}xRT",
        "",
    ]
    if timestamps:
        lines.append(f"{len(words)} words (native word timestamps)")
        lines.extend(
            f"{word['start']:7.2f}s - {word['end']:7.2f}s  {word['text']}" for word in words
        )
    else:
        lines.append("Enable 'Compute native word timestamps' to populate timed words.")
    timing_text = "\n".join(lines)

    _cleanup_old_exports()
    out_dir = Path(tempfile.mkdtemp(prefix="hkomi-transcribe-"))
    srt_path = out_dir / "transcript.srt"
    ass_path = out_dir / "transcript.ass"
    json_path = out_dir / "transcript.json"
    srt_path.write_text(format_srt(words, text, duration_s), encoding="utf-8")
    ass_path.write_text(format_ass(words, text, duration_s), encoding="utf-8")
    json_path.write_text(
        format_json(model_id, mode, text, words, duration_s, elapsed), encoding="utf-8"
    )
    return text, timing_text, str(srt_path), str(ass_path), str(json_path)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="hKomi Transcribe JA (Nano & Pico)") as demo:
        gr.Markdown(
            "# hKomi Transcribe JA (Nano & Pico)\n"
            "Japanese speech recognition with native word timestamps (80 ms CTC + 10 ms boundary head). "
            "Models: [hKomi on Hugging Face](https://huggingface.co/hKomi)."
        )
        with gr.Row():
            with gr.Column():
                audio_input = gr.Audio(
                    sources=["microphone", "upload"],
                    type="numpy",
                    label="Audio",
                )
                model_choice = gr.Dropdown(
                    choices=list(MODELS),
                    value=DEFAULT_MODEL,
                    label="Model",
                )
                mode = gr.Radio(
                    choices=["verbatim", "clean"],
                    value="verbatim",
                    label="Transcript mode",
                )
                timestamps = gr.Checkbox(
                    value=True,
                    label="Compute native word timestamps",
                )
                run_button = gr.Button("Transcribe", variant="primary")
            with gr.Column():
                transcript = gr.Textbox(label="Japanese Transcript", lines=4)
                timing = gr.Textbox(label="Timing & Native Word Timestamps", lines=12)
                with gr.Row():
                    srt_file = gr.File(label="Subtitles (.srt)")
                    ass_file = gr.File(label="Karaoke (.ass)")
                    json_file = gr.File(label="Metadata (.json)")

        sample_candidates = [
            Path(__file__).resolve().parent / "sample_ja.wav",
            Path(__file__).resolve().parent.parent / "samples" / "sample_ja.wav",
        ]
        sample_path = next((path for path in sample_candidates if path.is_file()), None)
        if sample_path is not None:
            gr.Examples(
                examples=[[str(sample_path), DEFAULT_MODEL, "verbatim", True]],
                inputs=[audio_input, model_choice, mode, timestamps],
                label="Bundled sample (16 kHz mono)",
            )

        run_button.click(
            fn=transcribe_ui,
            inputs=[audio_input, model_choice, mode, timestamps],
            outputs=[transcript, timing, srt_file, ass_file, json_file],
        )
        gr.Markdown(
            "Attribution: hKomi Nano JA (456M) and Pico JA (281M), Apache-2.0, hosted at "
            "[huggingface.co/hKomi](https://huggingface.co/hKomi). "
            "Model guide: [hkomi.com/models/nano-pico-ja](https://hkomi.com/models/nano-pico-ja/)."
        )
    return demo


def _allowed_example_paths() -> list[str]:
    candidates = [
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent.parent / "samples",
    ]
    return [str(p) for p in candidates if p.exists()]


demo = build_ui()

if __name__ == "__main__":
    demo.launch(allowed_paths=_allowed_example_paths())
