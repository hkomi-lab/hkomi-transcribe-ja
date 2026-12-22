import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from hkomi_transcribe import (
    MODELS,
    TranscriptionResult,
    WordSegment,
    export_subtitles,
    format_ass,
    format_json,
    format_srt,
    format_vtt,
    load_audio,
    normalize_pcm,
    resolve_model_id,
    transcribe_audio,
)
from hkomi_transcribe.subtitles import group_words_into_cues

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples" / "sample_ja.wav"
RESULTS_DIR = ROOT / "eval" / "results"


def _w(text: str, start: float, end: float) -> WordSegment:
    return WordSegment(text=text, start=start, end=end)


def test_models_and_resolve_model_id():
    assert MODELS["nano"] == "hKomi/hkomi-transcribe-nano-ja"
    assert MODELS["pico"] == "hKomi/hkomi-transcribe-pico-ja"
    assert resolve_model_id("nano") == "hKomi/hkomi-transcribe-nano-ja"
    assert resolve_model_id("pico") == "hKomi/hkomi-transcribe-pico-ja"
    assert resolve_model_id("org/custom-model") == "org/custom-model"
    assert resolve_model_id("/tmp/local-model") == "/tmp/local-model"


def test_normalize_pcm_signed_and_float():
    out = normalize_pcm(np.array([-32768, 0, 32767], dtype=np.int16))
    assert out.dtype == np.float32
    assert out.flags.c_contiguous
    assert out[0] == -1.0
    assert out[1] == 0.0
    assert out[2] == pytest.approx(32767 / 32768)
    assert float(out.min()) >= -1.0 and float(out.max()) <= 1.0

    out32 = normalize_pcm(np.array([-2147483648, 0, 2147483647], dtype=np.int32))
    assert out32.dtype == np.float32
    assert out32[0] == -1.0
    assert out32[1] == 0.0
    assert out32[2] == pytest.approx(1.0, abs=1e-6)

    floats = normalize_pcm(np.array([-2.0, 0.25, 2.0], dtype=np.float32))
    assert floats.dtype == np.float32
    assert floats.tolist() == [-1.0, 0.25, 1.0]


def test_normalize_pcm_uint8_is_centered_at_128():
    out = normalize_pcm(np.array([0, 128, 255], dtype=np.uint8))
    assert out.dtype == np.float32
    assert out[0] == -1.0
    assert out[1] == 0.0
    assert out[2] == pytest.approx(127 / 128)
    assert abs(float(out.mean())) < 0.1

    uint16 = normalize_pcm(np.array([0, 32768, 65535], dtype=np.uint16))
    assert uint16[1] == 0.0
    assert uint16[0] == -1.0
    assert uint16[2] == pytest.approx(32767 / 32768)


def test_load_audio_real_sample():
    wav = load_audio(SAMPLE)
    assert isinstance(wav, np.ndarray)
    assert wav.dtype == np.float32
    assert wav.ndim == 1
    assert wav.flags.c_contiguous
    duration = len(wav) / 16000
    assert 4.6 <= duration <= 4.8
    assert float(np.max(np.abs(wav))) > 0.01
    assert float(np.max(np.abs(wav))) <= 1.0


def test_load_audio_resamples_48khz_to_16khz(tmp_path: Path):
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    path = tmp_path / "tone_48k.wav"
    sf.write(path, tone, sr, subtype="PCM_16")

    wav = load_audio(path)
    assert wav.dtype == np.float32
    assert wav.ndim == 1
    assert wav.flags.c_contiguous
    assert abs(len(wav) - 16000) <= 4
    assert float(np.max(np.abs(wav))) == pytest.approx(0.5, abs=0.02)


def test_load_audio_downmixes_stereo(tmp_path: Path):
    sr = 16000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    stereo = np.stack([0.4 * np.sin(2 * np.pi * 220 * t), 0.4 * np.sin(2 * np.pi * 220 * t)], axis=1)
    path = tmp_path / "stereo.wav"
    sf.write(path, stereo, sr, subtype="PCM_16")
    wav = load_audio(path)
    assert wav.ndim == 1
    assert len(wav) == sr // 2
    assert wav.dtype == np.float32


def test_group_words_empty_and_basic():
    assert group_words_into_cues([]) == []
    words = [_w("事故", 0.0, 0.3), _w("原因", 0.35, 0.8)]
    cues = group_words_into_cues(words)
    assert len(cues) == 1
    assert [w.text for w in cues[0]] == ["事故", "原因"]


def test_group_words_splits_on_pause_gap():
    words = [_w("あ", 0.0, 0.2), _w("い", 0.3, 0.5), _w("う", 1.2, 1.4)]
    cues = group_words_into_cues(words, pause_gap=0.6)
    assert [[w.text for w in cue] for cue in cues] == [["あ", "い"], ["う"]]


@pytest.mark.parametrize("punct", ["。", "！", "？", "!", "?"])
def test_group_words_splits_on_sentence_punctuation(punct):
    words = [_w("です" + punct, 0.0, 0.5), _w("次", 0.55, 0.9)]
    cues = group_words_into_cues(words)
    assert [[w.text for w in cue] for cue in cues] == [["です" + punct], ["次"]]


def test_group_words_splits_on_max_chars_and_duration():
    words = [_w("12345", 0.0, 0.5), _w("67890", 0.6, 1.1), _w("abcde", 1.2, 1.7)]
    cues = group_words_into_cues(words, max_chars=10)
    assert [[w.text for w in cue] for cue in cues] == [["12345", "67890"], ["abcde"]]

    long_words = [_w("a", 0.0, 1.0), _w("b", 1.1, 2.1), _w("c", 2.2, 3.2)]
    cues = group_words_into_cues(long_words, max_duration=2.5)
    assert [[w.text for w in cue] for cue in cues] == [["a", "b"], ["c"]]


def test_format_srt_and_fallback():
    result = TranscriptionResult(
        text="事故原因の究明は急いでもらいたい",
        words=[_w("事故原因の", 0.0, 1.0), _w("究明は", 1.05, 1.5), _w("急いでもらいたい", 1.6, 2.8)],
        duration_s=2.8,
        inference_s=0.01,
        model_id="hKomi/hkomi-transcribe-nano-ja",
        mode="verbatim",
    )
    srt = format_srt(result, max_chars=100)
    assert srt.startswith("1\n00:00:00,000 --> 00:00:02,800\n")
    assert "事故原因の究明は急いでもらいたい" in srt
    assert srt.endswith("\n")

    fallback = TranscriptionResult(text="テスト", duration_s=3.2)
    fallback_srt = format_srt(fallback)
    assert "00:00:00,000 --> 00:00:03,200" in fallback_srt
    assert fallback_srt.strip().splitlines()[-1] == "テスト"
    assert format_srt(TranscriptionResult(text="")) == ""


def test_format_srt_cue_numbering_and_multiple_cues():
    result = TranscriptionResult(
        text="一文目。二文目。",
        words=[_w("一文目。", 0.0, 0.8), _w("二文目。", 1.0, 1.8)],
        duration_s=1.8,
    )
    srt = format_srt(result)
    blocks = srt.strip().split("\n\n")
    assert len(blocks) == 2
    assert blocks[0].startswith("1\n00:00:00,000 --> 00:00:00,800\n")
    assert blocks[1].startswith("2\n00:00:01,000 --> 00:00:01,800\n")


def test_format_vtt():
    result = TranscriptionResult(
        text="事故原因の究明",
        words=[_w("事故原因の", 0.0, 1.0), _w("究明", 1.05, 1.5)],
        duration_s=1.5,
    )
    vtt = format_vtt(result, max_chars=100)
    assert vtt.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:01.500" in vtt
    assert "事故原因の究明" in vtt
    assert "," not in vtt.splitlines()[2].split(" --> ")[0]


def test_format_ass_karaoke_and_gap():
    result = TranscriptionResult(
        text="事故原因",
        words=[_w("事故", 0.0, 0.5), _w("原因", 0.8, 1.2)],
        duration_s=1.2,
    )
    ass = format_ass(result, max_chars=100)
    assert "[Script Info]" in ass
    assert "ScriptType: v4.00+" in ass
    assert "[V4+ Styles]" in ass
    assert "[Events]" in ass
    assert "Style: Default,Noto Sans CJK JP," in ass
    dialogues = [line for line in ass.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogues) == 1
    assert dialogues[0] == (
        "Dialogue: 0,0:00:00.00,0:00:01.20,Default,,0,0,0,,"
        r"{\k50}事故{\k30}{\k40}原因"
    )
    assert r"{\k30}" in dialogues[0]

    plain = format_ass(result, max_chars=100, karaoke=False)
    plain_dialogues = [line for line in plain.splitlines() if line.startswith("Dialogue:")]
    assert r"\k" not in plain_dialogues[0]
    assert plain_dialogues[0].endswith("事故原因")


def test_format_ass_escapes_braces_and_newlines():
    result = TranscriptionResult(
        text="a{b}\nc",
        words=[_w("a{b}\nc", 0.0, 0.4)],
        duration_s=0.4,
    )
    ass = format_ass(result, karaoke=False)
    dialogue_lines = [line for line in ass.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogue_lines) == 1
    assert r"a\{b\}\Nc" in dialogue_lines[0]
    assert "a{b}\nc" not in dialogue_lines[0]
    assert dialogue_lines[0].startswith("Dialogue: 0,0:00:00.00,0:00:00.40,")


def test_format_ass_fallback_and_font():
    result = TranscriptionResult(text="テスト", duration_s=2.0)
    ass = format_ass(result, font_name="Test Font")
    assert "Style: Default,Test Font," in ass
    dialogue = [line for line in ass.splitlines() if line.startswith("Dialogue:")][0]
    assert dialogue.endswith("テスト")
    assert "0:00:00.00,0:00:02.00" in dialogue


def test_format_ass_contiguous_10ms_words_no_gap_and_exact_duration():
    result = TranscriptionResult(
        text="あい",
        words=[_w("あ", 3.44, 3.51), _w("い", 3.51, 3.68)],
        duration_s=3.68,
    )
    ass = format_ass(result, max_chars=100)
    dialogue = [line for line in ass.splitlines() if line.startswith("Dialogue:")][0]
    assert r"{\k1}" not in dialogue
    assert r"{\k7}あ{\k17}い" in dialogue

    fields = dialogue.split(",")
    start_cs = _ass_cs(fields[1])
    end_cs = _ass_cs(fields[2])
    karaoke_total = sum(int(value) for value in re.findall(r"\\k(\d+)", dialogue))
    assert start_cs == 344
    assert end_cs == 368
    assert karaoke_total == end_cs - start_cs == 24


def _ass_cs(timestamp: str) -> int:
    hours, minutes, rest = timestamp.split(":")
    seconds, centis = rest.split(".")
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 100 + int(centis)


def test_srt_and_vtt_zero_duration_word_get_positive_end():
    result = TranscriptionResult(text="あ", words=[_w("あ", 1.0, 1.0)], duration_s=1.0)
    srt = format_srt(result)
    vtt = format_vtt(result)
    assert "00:00:01,000 --> 00:00:01,010" in srt
    assert "00:00:01.000 --> 00:00:01.010" in vtt


def test_transcribe_audio_accepts_plain_tensor_output(monkeypatch):
    import contextlib
    import types

    class FakeTensor:
        def __init__(self, value=0.0, floating=True):
            self.value = value
            self._floating = floating

        def is_floating_point(self):
            return self._floating

        def to(self, *args, **kwargs):
            return self

        def clone(self):
            return FakeTensor(self.value, self._floating)

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = FakeTensor
    fake_torch.device = lambda name: name
    fake_torch.inference_mode = lambda: contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeProcessor:
        def apply_transcription_request(self, wav, language, transcript_mode):
            return {
                "input_features": FakeTensor(0.0, True),
                "attention_mask": FakeTensor(1, False),
                "decoder_input_ids": FakeTensor(1, False),
                "audio_chunk_index": [(0, None)],
            }

        def decode(self, sequences, skip_special_tokens=True, audio_chunk_index=None):
            assert isinstance(sequences, FakeTensor)
            assert audio_chunk_index == [(0, None)]
            return ["テスト"]

    class FakeModel:
        dtype = "float32"
        device = "cpu"

        def generate(self, **kwargs):
            assert "return_alignment_logits" not in kwargs
            return FakeTensor(12345, False)

        def parameters(self):
            return []

    wav = np.zeros(1600, dtype=np.float32)
    result = transcribe_audio(
        FakeModel(),
        FakeProcessor(),
        wav,
        model_id="hKomi/hkomi-transcribe-nano-ja",
        mode="clean",
        timestamps=False,
        device="cpu",
    )
    assert result.text == "テスト"
    assert result.words == []
    assert result.duration_s == pytest.approx(0.1)
    assert result.model_id == "hKomi/hkomi-transcribe-nano-ja"
    assert result.mode == "clean"


def test_transcribe_audio_empty_audio_returns_empty_result():
    result = transcribe_audio(
        None,
        None,
        np.array([], dtype=np.float32),
        model_id="hKomi/hkomi-transcribe-nano-ja",
        mode="clean",
    )
    assert result.text == ""
    assert result.words == []
    assert result.duration_s == 0.0
    assert result.inference_s == 0.0
    assert result.model_id == "hKomi/hkomi-transcribe-nano-ja"
    assert result.mode == "clean"


def test_format_json_preserves_canonical_text_and_utf8():
    result = TranscriptionResult(
        text="敵",
        words=[_w("事故", 0.0, 0.5)],
        duration_s=2.5,
        inference_s=0.01,
        model_id="hKomi/hkomi-transcribe-nano-ja",
        mode="clean",
    )
    raw = format_json(result)
    assert "敵" in raw
    assert "\\u654c" not in raw.lower()
    payload = json.loads(raw)
    assert payload["model"] == "hKomi/hkomi-transcribe-nano-ja"
    assert payload["mode"] == "clean"
    assert payload["text"] == "敵"
    assert payload["duration_s"] == 2.5
    assert payload["inference_s"] == 0.01
    assert payload["rtf_x"] == 250.0
    assert payload["words"] == [{"text": "事故", "start": 0.0, "end": 0.5}]


def test_ass_escape_literal_backslash_sequences_and_trailing_backslash():
    result = TranscriptionResult(
        text="foo\\bar",
        words=[_w("foo\\", 0.0, 0.5), _w("bar", 0.5, 1.0)],
        duration_s=1.0,
    )
    ass = format_ass(result, karaoke=True, max_chars=100)
    dialogue = [line for line in ass.splitlines() if line.startswith("Dialogue:")][0]
    assert "foo\\\u2060{\\k50}bar" in dialogue
    assert "foo\\{\\k50}bar" not in dialogue

    literals = TranscriptionResult(
        text="a\\Nb\\hc\\",
        words=[_w("a\\Nb\\hc\\", 0.0, 0.5)],
        duration_s=0.5,
    )
    ass_literals = format_ass(literals, karaoke=False)
    dialogue_literals = [
        line for line in ass_literals.splitlines() if line.startswith("Dialogue:")
    ][0]
    assert "\\\u2060N" in dialogue_literals
    assert "\\\u2060h" in dialogue_literals
    assert dialogue_literals.endswith("a\\\u2060Nb\\\u2060hc\\\u2060")


def test_negative_start_segment_gets_nonzero_duration():
    result = TranscriptionResult(
        text="あ",
        words=[_w("あ", -0.5, -0.4)],
        duration_s=0.5,
    )
    srt = format_srt(result)
    vtt = format_vtt(result)
    assert "00:00:00,000 --> 00:00:00,010" in srt
    assert "00:00:00.000 --> 00:00:00.010" in vtt


def test_format_ass_whitespace_only_words_produce_no_dialogue():
    result = TranscriptionResult(
        text="   ",
        words=[_w("   ", 0.0, 1.0), _w("\t", 1.0, 2.0)],
        duration_s=2.0,
    )
    ass = format_ass(result, karaoke=True)
    assert [line for line in ass.splitlines() if line.startswith("Dialogue:")] == []


def test_non_finite_timestamps_are_sanitized():
    nan = float("nan")
    inf = float("inf")
    result = TranscriptionResult(
        text="あい",
        words=[_w("あ", nan, inf), _w("い", -inf, nan)],
        duration_s=nan,
    )
    srt = format_srt(result)
    vtt = format_vtt(result)
    ass = format_ass(result, karaoke=True)
    assert "nan" not in srt.lower()
    assert "nan" not in vtt.lower()
    assert "nan" not in ass.lower()
    assert "00:00:00,000 --> 00:00:00,010" in srt
    assert "00:00:00.000 --> 00:00:00.010" in vtt
    assert "Dialogue: 0,0:00:00.00,0:00:00.02" in ass


def test_export_subtitles_dispatch():
    result = TranscriptionResult(
        text="テスト",
        words=[_w("テスト", 0.0, 1.0)],
        duration_s=1.0,
        inference_s=0.1,
        model_id="hKomi/hkomi-transcribe-pico-ja",
    )
    assert export_subtitles(result, "txt") == "テスト"
    assert "00:00:00,000 --> 00:00:01,000" in export_subtitles(result, "srt")
    assert export_subtitles(result, "vtt").startswith("WEBVTT")
    assert "[Events]" in export_subtitles(result, "ass")
    assert json.loads(export_subtitles(result, "json"))["text"] == "テスト"
    with pytest.raises(ValueError):
        export_subtitles(result, "docx")


def test_cli_help_smoke():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "hkomi_transcribe.cli", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0
    for flag in (
        "--model",
        "--mode",
        "--format",
        "--output",
        "--no-timestamps",
        "--device",
        "--dtype",
        "--deterministic",
        "--max-chars",
        "--no-karaoke",
    ):
        assert flag in proc.stdout


CSV_SPECS = {
    "asr_ja_bench_v1_1.csv": {
        "rows": 6,
        "columns": [
            "model",
            "mode",
            "params_m",
            "fleurs_strict",
            "jsut_strict",
            "jvnv_strict",
            "tedxjp10k_6246_strict",
            "speech_bsd_strict",
            "pub_weights_23_38h_strict",
            "pub_weights_flex",
            "pub_weights_kana",
            "measured_weighted_20_72h_strict",
            "measured_weighted_flex",
            "measured_weighted_kana",
            "speed_5subset_xrt",
        ],
    },
    "fleurs_15models.csv": {
        "rows": 15,
        "columns": [
            "model",
            "hf_repo",
            "params_m",
            "fleurs_jacer_strict_cer",
            "speed_xrt",
            "peak_vram_gib",
            "musan_clips_of_100",
            "license",
        ],
    },
    "five_gate_comparison.csv": {
        "rows": 11,
        "columns": [
            "model",
            "params_m",
            "fleurs_nfkc_cer",
            "reazonspeech_s0_cer",
            "reazonspeech_domain",
            "cv22_ja_cer",
            "yodas2_dev_cer",
            "avg4_cer",
            "speed_fleurs_xrt",
            "vram_fleurs_gib",
            "musan_clips_of_100",
            "musan_ch_per_min",
        ],
    },
    "gguf_quantization_parity.csv": {
        "rows": 14,
        "columns": [
            "family",
            "file",
            "quant",
            "size_mib",
            "fleurs_nfkc_cer",
            "reazonspeech_zs_cer",
            "cv22_ja_cer",
            "yodas2_dev_cer",
            "avg4_cer",
            "musan_clips_of_100",
            "musan_ch_per_min",
            "cuda_allspeech_bs16_xrt",
            "cpu_ryzen7700x_16t_bs1_xrt",
            "model_load_ms",
        ],
    },
}


def _read_csv(name: str):
    path = RESULTS_DIR / name
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return reader.fieldnames, rows


@pytest.mark.parametrize("name", sorted(CSV_SPECS))
def test_result_csv_integrity(name: str):
    spec = CSV_SPECS[name]
    fieldnames, rows = _read_csv(name)
    assert fieldnames == spec["columns"]
    assert len(rows) == spec["rows"]
    for row in rows:
        assert None not in row
        assert len(row) == len(spec["columns"])
        for key, value in row.items():
            assert value is not None
            assert value.strip().lower() not in {"nan", "none", "null"}
        assert row[fieldnames[0]].strip() != ""


def test_result_csv_values_and_ordering():
    _, bench = _read_csv("asr_ja_bench_v1_1.csv")
    by_key = {(row["model"], row["mode"]): row for row in bench}
    nano_verbatim = by_key[("hKomi/hkomi-transcribe-nano-ja", "verbatim")]
    nano_clean = by_key[("hKomi/hkomi-transcribe-nano-ja", "clean")]
    pico_clean = by_key[("hKomi/hkomi-transcribe-pico-ja", "clean")]
    assert float(nano_verbatim["fleurs_strict"]) == 3.21
    assert float(nano_verbatim["pub_weights_23_38h_strict"]) == 6.29
    assert float(nano_verbatim["pub_weights_flex"]) == 4.11
    assert float(nano_verbatim["pub_weights_kana"]) == 2.78
    assert float(nano_verbatim["measured_weighted_20_72h_strict"]) == 6.08
    assert float(nano_clean["fleurs_strict"]) == 3.20
    assert float(pico_clean["measured_weighted_kana"]) == 3.38
    assert float(nano_verbatim["speed_5subset_xrt"]) == 801.1
    assert by_key[("CohereLabs/cohere-transcribe-2.0 (teacher)", "clean")]["pub_weights_flex"] == ""

    _, fleurs = _read_csv("fleurs_15models.csv")
    cers = [float(row["fleurs_jacer_strict_cer"]) for row in fleurs]
    assert cers == sorted(cers)
    assert len([row for row in fleurs if row["model"] == "hKomi Nano JA"]) == 1
    assert all(int(row["musan_clips_of_100"]) <= 100 for row in fleurs)

    _, five = _read_csv("five_gate_comparison.csv")
    nano_five = next(row for row in five if row["model"].startswith("hKomi/hkomi-transcribe-nano-ja"))
    assert float(nano_five["fleurs_nfkc_cer"]) == 3.33
    assert float(nano_five["avg4_cer"]) == 17.75
    assert float(nano_five["musan_ch_per_min"]) == 11.10

    _, gguf = _read_csv("gguf_quantization_parity.csv")
    assert sum(row["family"] == "nano" for row in gguf) == 7
    assert sum(row["family"] == "pico" for row in gguf) == 7
    assert sum("PyTorch BF16 (reference)" == row["file"] for row in gguf) == 2
    ref_rows = [row for row in gguf if row["file"] == "PyTorch BF16 (reference)"]
    assert all(row["cuda_allspeech_bs16_xrt"] == "" for row in ref_rows)
    assert all(row["cpu_ryzen7700x_16t_bs1_xrt"] == "" for row in ref_rows)
    nano_q8 = next(row for row in gguf if row["file"] == "hkomi-transcribe-nano-ja-Q8_0.gguf")
    assert float(nano_q8["size_mib"]) == 503.3
    assert float(nano_q8["cpu_ryzen7700x_16t_bs1_xrt"]) == 20.1


def test_subtitles_non_overlapping_on_zero_duration_words():
    result = TranscriptionResult(
        text="はい。次です。",
        words=[
            WordSegment(text="はい。", start=1.0, end=1.0),
            WordSegment(text="次です。", start=1.0, end=1.0),
        ],
        duration_s=2.0,
        inference_s=0.1,
    )
    srt = format_srt(result)
    assert "00:00:01,000 --> 00:00:01,010" in srt
    assert "00:00:01,010 --> 00:00:01,020" in srt

    vtt = format_vtt(result)
    assert "00:00:01.000 --> 00:00:01.010" in vtt
    assert "00:00:01.010 --> 00:00:01.020" in vtt

    ass = format_ass(result)
    dialogue_lines = [line for line in ass.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogue_lines) == 2
    end_1 = dialogue_lines[0].split(",")[2]
    start_2 = dialogue_lines[1].split(",")[1]
    assert start_2 >= end_1


def test_subtitles_whitespace_words_fallback_to_text():
    result = TranscriptionResult(
        text="テスト音声",
        words=[WordSegment(text="   ", start=0.0, end=0.5)],
        duration_s=1.0,
    )
    srt = format_srt(result)
    assert "テスト音声" in srt


def test_format_json_sanitizes_non_finite_values():
    result = TranscriptionResult(
        text="テスト",
        words=[WordSegment(text="テスト", start=float("nan"), end=float("inf"))],
        duration_s=float("nan"),
        inference_s=float("inf"),
        model_id="hKomi/hkomi-transcribe-nano-ja",
        mode="verbatim",
    )
    rendered = format_json(result)
    parsed = json.loads(rendered)
    assert parsed["duration_s"] == 0.0
    assert parsed["inference_s"] == 0.0
    assert parsed["rtf_x"] == 0.0
    assert parsed["words"][0]["start"] == 0.0
    assert parsed["words"][0]["end"] == 0.0


def test_transcribe_audio_empty_channel_2d_array():
    wav = np.zeros((1600, 0), dtype=np.float32)
    res = transcribe_audio(None, None, wav, model_id="nano", mode="verbatim")
    assert res.text == ""
    assert res.words == []
    assert res.duration_s == 0.0


def test_cli_txt_format_skips_timestamps(monkeypatch, capsys):
    from hkomi_transcribe import cli

    captured = {}

    monkeypatch.setattr(cli, "load_audio", lambda path: np.zeros(1600, dtype=np.float32))
    monkeypatch.setattr(cli, "load_model", lambda *a, **kw: (None, None, "cpu"))

    def fake_transcribe(model, proc, wav, **kwargs):
        captured.update(kwargs)
        return TranscriptionResult(text="出力テキスト", duration_s=0.1, inference_s=0.01, model_id="nano")

    monkeypatch.setattr(cli, "transcribe_audio", fake_transcribe)
    assert cli.main(["dummy.wav", "--format", "txt"]) == 0
    assert captured["timestamps"] is False
    assert "出力テキスト" in capsys.readouterr().out

    assert cli.main(["dummy.wav", "--format", "srt"]) == 0
    assert captured["timestamps"] is True


def test_collect_musan_files_excludes_speech_and_stratifies(tmp_path):
    from eval_fleurs_musan import collect_musan_files

    (tmp_path / "speech").mkdir()
    (tmp_path / "noise").mkdir()
    (tmp_path / "music").mkdir()
    for i in range(10):
        (tmp_path / "speech" / f"s{i:02d}.wav").write_bytes(b"")
        (tmp_path / "noise" / f"n{i:02d}.wav").write_bytes(b"")
        (tmp_path / "music" / f"m{i:02d}.wav").write_bytes(b"")

    selected = collect_musan_files(tmp_path, limit=6)
    assert len(selected) == 6
    assert all("speech" not in p.parts for p in selected)
    assert sum("noise" in p.parts for p in selected) == 3
    assert sum("music" in p.parts for p in selected) == 3

