"""Subtitle cue grouping and SRT / WebVTT / ASS / JSON exporters."""

from __future__ import annotations

import json
import math
from typing import Any

from .transcribe import TranscriptionResult, WordSegment

SENTENCE_END = "。！？!?"


def _safe_seconds(value: Any) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return 0.0
    return seconds if math.isfinite(seconds) else 0.0


def group_words_into_cues(
    words: list[WordSegment],
    *,
    max_chars: int = 24,
    max_duration: float = 5.0,
    pause_gap: float = 0.6,
) -> list[list[WordSegment]]:
    """Split timed words into readable subtitle cues."""
    if not words:
        return []
    cues: list[list[WordSegment]] = []
    current: list[WordSegment] = []
    cur_chars = 0
    for word in words:
        if not current:
            current = [word]
            cur_chars = len(word.text)
            continue
        prev = current[-1]
        gap = word.start - prev.end
        would_chars = cur_chars + len(word.text)
        duration = word.end - current[0].start
        sentence_end = bool(prev.text) and prev.text[-1] in SENTENCE_END
        if (
            gap >= pause_gap
            or sentence_end
            or would_chars > max_chars
            or duration > max_duration
        ):
            cues.append(current)
            current = [word]
            cur_chars = len(word.text)
        else:
            current.append(word)
            cur_chars = would_chars
    if current:
        cues.append(current)
    return cues


def _resolve_cues(
    result: TranscriptionResult,
    *,
    max_chars: int,
    max_duration: float,
    pause_gap: float,
) -> list[list[WordSegment]]:
    cues = [
        cue
        for cue in group_words_into_cues(
            result.words,
            max_chars=max_chars,
            max_duration=max_duration,
            pause_gap=pause_gap,
        )
        if _cue_text(cue)
    ]
    if cues:
        return cues
    text = (result.text or "").strip()
    if not text:
        return []
    return [[WordSegment(text=text, start=0.0, end=max(_safe_seconds(result.duration_s), 0.01))]]


def _cue_text(cue: list[WordSegment]) -> str:
    return "".join(word.text for word in cue).strip()


def _clock_ms(seconds: float, *, separator: str) -> str:
    ms = max(0, int(round(_safe_seconds(seconds) * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{separator}{ms:03d}"


def format_srt(
    result: TranscriptionResult,
    *,
    max_chars: int = 24,
    max_duration: float = 5.0,
    pause_gap: float = 0.6,
) -> str:
    """Render SubRip (.srt) with comma millisecond timestamps."""
    blocks: list[str] = []
    cues = _resolve_cues(
        result,
        max_chars=max_chars,
        max_duration=max_duration,
        pause_gap=pause_gap,
    )
    prev_end_ms = 0
    for cue in cues:
        text = _cue_text(cue)
        if not text:
            continue
        start_ms = max(prev_end_ms, int(round(max(0.0, _safe_seconds(cue[0].start)) * 1000)))
        end_ms = max(start_ms + 10, int(round(max(0.0, _safe_seconds(cue[-1].end)) * 1000)))
        prev_end_ms = end_ms
        start = _clock_ms(start_ms / 1000.0, separator=",")
        end = _clock_ms(end_ms / 1000.0, separator=",")
        blocks.append(f"{len(blocks) + 1}\n{start} --> {end}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def format_vtt(
    result: TranscriptionResult,
    *,
    max_chars: int = 24,
    max_duration: float = 5.0,
    pause_gap: float = 0.6,
) -> str:
    """Render WebVTT (.vtt) with dot millisecond timestamps."""
    blocks: list[str] = []
    cues = _resolve_cues(
        result,
        max_chars=max_chars,
        max_duration=max_duration,
        pause_gap=pause_gap,
    )
    prev_end_ms = 0
    for cue in cues:
        text = _cue_text(cue)
        if not text:
            continue
        start_ms = max(prev_end_ms, int(round(max(0.0, _safe_seconds(cue[0].start)) * 1000)))
        end_ms = max(start_ms + 10, int(round(max(0.0, _safe_seconds(cue[-1].end)) * 1000)))
        prev_end_ms = end_ms
        start = _clock_ms(start_ms / 1000.0, separator=".")
        end = _clock_ms(end_ms / 1000.0, separator=".")
        blocks.append(f"{start} --> {end}\n{text}")
    body = "\n\n".join(blocks)
    return "WEBVTT\n\n" + body + ("\n" if body else "")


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


def format_ass(
    result: TranscriptionResult,
    *,
    max_chars: int = 24,
    max_duration: float = 5.0,
    pause_gap: float = 0.6,
    karaoke: bool = True,
    font_name: str = "Noto Sans CJK JP",
) -> str:
    """Render an ASS v4.00+ script with optional word-level karaoke tags."""
    safe_font = font_name.replace(",", " ")
    header = [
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
    lines = list(header)

    cues = _resolve_cues(
        result,
        max_chars=max_chars,
        max_duration=max_duration,
        pause_gap=pause_gap,
    )
    prev_cue_end_cs = 0
    for cue in cues:
        plain_text = _cue_text(cue)
        if not plain_text:
            continue
        has_words = bool(result.words) and len(cue) > 0
        cue_start_s = max(0.0, _safe_seconds(cue[0].start))
        cue_start_cs = max(prev_cue_end_cs, int(round(cue_start_s * 100)))
        if karaoke and has_words:
            cursor_cs = cue_start_cs
            parts: list[str] = []
            for word in cue:
                w_start_s = max(0.0, _safe_seconds(word.start))
                w_end_s = max(0.0, _safe_seconds(word.end))
                w_start_cs = max(cursor_cs, int(round(w_start_s * 100)))
                gap_cs = w_start_cs - cursor_cs
                if gap_cs > 0:
                    parts.append(f"{{\\k{gap_cs}}}")
                w_end_cs = max(w_start_cs + 1, int(round(w_end_s * 100)))
                dur_cs = w_end_cs - w_start_cs
                parts.append(f"{{\\k{dur_cs}}}{_ass_escape(word.text)}")
                cursor_cs = w_end_cs
            cue_end_cs = max(
                cursor_cs,
                int(round(max(0.0, _safe_seconds(cue[-1].end)) * 100)),
                cue_start_cs + 1,
            )
            text = "".join(parts)
        else:
            text = _ass_escape(plain_text)
            cue_end_cs = max(
                int(round(max(0.0, _safe_seconds(cue[-1].end)) * 100)),
                cue_start_cs + 1,
            )
        if not text:
            continue
        prev_cue_end_cs = cue_end_cs
        lines.append(
            f"Dialogue: 0,{_ass_time_cs(cue_start_cs)},{_ass_time_cs(cue_end_cs)},Default,,0,0,0,,{text}"
        )
    return "\n".join(lines) + "\n"


def format_json(result: TranscriptionResult) -> str:
    """Render a UTF-8 JSON transcript with metadata and timed words."""
    duration_s = max(0.0, _safe_seconds(result.duration_s))
    inference_s = max(0.0, _safe_seconds(result.inference_s))
    raw_rtf = duration_s / inference_s if inference_s > 0 else 0.0
    rtf_x = round(_safe_seconds(raw_rtf), 2)
    payload: dict[str, Any] = {
        "model": result.model_id,
        "mode": result.mode,
        "duration_s": round(duration_s, 3),
        "inference_s": round(inference_s, 3),
        "rtf_x": rtf_x,
        "text": result.text,
        "words": [
            {
                "text": word.text,
                "start": round(max(0.0, _safe_seconds(word.start)), 3),
                "end": round(max(0.0, _safe_seconds(word.end)), 3),
            }
            for word in result.words
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)


def export_subtitles(result: TranscriptionResult, fmt: str, **kwargs: Any) -> str:
    """Dispatch to the requested output format."""
    fmt = fmt.lower().lstrip(".")
    if fmt == "txt":
        return result.text
    if fmt == "srt":
        return format_srt(result, **kwargs)
    if fmt == "vtt":
        return format_vtt(result, **kwargs)
    if fmt == "ass":
        return format_ass(result, **kwargs)
    if fmt == "json":
        return format_json(result)
    raise ValueError(f"Unsupported subtitle format: {fmt!r}")
