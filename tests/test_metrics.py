import math
import sys
import types

import pytest

from metrics import (
    CerBreakdown,
    TimestampDriftSummary,
    compute_cer_breakdown,
    compute_timestamp_drift,
    lev_sdi,
    norm_ja,
)


def test_norm_ja_nfkc_lowercase_and_punctuation():
    assert norm_ja("ＡＢＣ，こんにちは。") == "abcこんにちは"
    assert norm_ja("  テスト です！ ") == "テストです"
    assert norm_ja("A B。", strip_punct=False) == "ab。"
    assert norm_ja(None) == ""
    assert norm_ja("「カタカナ」・テスト") == "カタカナテスト"


def test_lev_sdi_operations():
    assert lev_sdi("abc", "abc") == (0, 0, 0)
    assert lev_sdi("abc", "axc") == (1, 0, 0)
    assert lev_sdi("abc", "ac") == (0, 1, 0)
    assert lev_sdi("ac", "abc") == (0, 0, 1)
    assert lev_sdi("", "") == (0, 0, 0)
    assert lev_sdi("", "ab") == (0, 0, 2)
    assert lev_sdi("ab", "") == (0, 2, 0)


def test_compute_cer_breakdown_counts_and_rates():
    result = compute_cer_breakdown(["abc", "defg"], ["axc", "def"])
    assert isinstance(result, CerBreakdown)
    assert result.substitutions == 1
    assert result.deletions == 1
    assert result.insertions == 0
    assert result.ref_chars == 7
    assert result.empty_hyps == 0
    assert result.cer == pytest.approx(100.0 * 2 / 7)
    assert result.sub_rate == pytest.approx(100.0 / 7)
    assert result.del_rate == pytest.approx(100.0 / 7)
    assert result.ins_rate == 0.0
    assert result.per_utt_cer == pytest.approx([1 / 3, 1 / 4])


def test_compute_cer_breakdown_empty_hyps_and_mismatch():
    result = compute_cer_breakdown(["あいう", ""], ["", "x"])
    assert result.empty_hyps == 1
    assert result.deletions == 3
    assert result.insertions == 1
    assert result.ref_chars == 3
    assert result.cer == pytest.approx(100.0 * 4 / 3)
    with pytest.raises(ValueError):
        compute_cer_breakdown(["a"], ["a", "b"])


def test_compute_cer_breakdown_strip_punct_toggle():
    stripped = compute_cer_breakdown(["こんにちは。"], ["こんにちは"])
    keep = compute_cer_breakdown(["こんにちは。"], ["こんにちは"], strip_punct=False)
    assert stripped.cer == 0.0
    assert keep.cer > 0.0


def test_compute_timestamp_drift_matching_words():
    ref = [{"chunks": [{"text": "事故", "timestamp": (0.1, 0.3)}, {"text": "原因", "timestamp": (0.4, 0.6)}]}]
    cand = [{"chunks": [{"text": "事故", "timestamp": (0.11, 0.31)}, {"text": "原因", "timestamp": (0.42, 0.62)}]}]
    summary = compute_timestamp_drift(ref, cand)
    assert isinstance(summary, TimestampDriftSummary)
    assert summary.aligned_utts == 1
    assert summary.total_utts == 1
    assert summary.matched_words == 2
    assert summary.unaligned_words == 0
    assert summary.alignment_errors == 0
    assert summary.start_mae_ms == pytest.approx(15.0)
    assert summary.end_mae_ms == pytest.approx(15.0)
    assert summary.mean_mae_ms == pytest.approx(15.0)
    assert summary.p95_mae_ms == pytest.approx(20.0)


def test_compute_timestamp_drift_skips_mismatched_text_and_counts_errors():
    ref = [{"chunks": [{"text": "事故", "timestamp": (0.1, 0.3)}]}]
    cand = [
        {
            "chunks": [{"text": "救命", "timestamp": (0.1, 0.3)}],
            "unaligned_words": [{"text": "事故", "index": 0}],
            "alignment_error": "no placement",
        }
    ]
    summary = compute_timestamp_drift(ref, cand)
    assert summary.aligned_utts == 0
    assert summary.matched_words == 0
    assert summary.unaligned_words == 1
    assert summary.alignment_errors == 1
    assert math.isnan(summary.mean_mae_ms)


def test_compute_jacer_metrics_scales_fractions_to_percent(monkeypatch):
    from eval_asr_ja_bench import compute_jacer_metrics

    fake = types.ModuleType("jacer")
    fake.METRICS = ["strict", "flex", "kana"]
    fake.cer = lambda refs, hyps, metrics: [0.0321, 0.0410, 0.0278]
    monkeypatch.setitem(sys.modules, "jacer", fake)

    scores = compute_jacer_metrics(["ref"], ["hyp"])
    assert scores["strict"] == pytest.approx(3.21)
    assert scores["flex"] == pytest.approx(4.10)
    assert scores["kana"] == pytest.approx(2.78)


def test_compute_timestamp_drift_length_mismatch_and_empty():
    with pytest.raises(ValueError):
        compute_timestamp_drift([], [{}])
    summary = compute_timestamp_drift([{"chunks": []}], [{"chunks": []}])
    assert summary.aligned_utts == 0
    assert summary.total_utts == 1
    assert math.isnan(summary.p95_mae_ms)


def test_load_fleurs_parquet_uses_data_files(monkeypatch):
    from eval_fleurs_musan import load_fleurs

    calls = {}

    class FakeDataset:
        column_names = []

        def __iter__(self):
            return iter([])

    def fake_load_dataset(*args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        return FakeDataset()

    fake = types.ModuleType("datasets")
    fake.Audio = lambda decode=False: None
    fake.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake)

    rows = load_fleurs("google/fleurs", "ja_jp", "test", revision="refs/convert/parquet")
    assert rows == []
    assert calls["args"] == ("google/fleurs",)
    assert calls["kwargs"] == {
        "data_files": {"test": "ja_jp/test/*.parquet"},
        "split": "test",
        "revision": "refs/convert/parquet",
    }


def test_evaluate_musan_caps_clip_duration(monkeypatch, tmp_path):
    import numpy as np

    import eval_fleurs_musan
    import hkomi_transcribe

    clip = tmp_path / "noise.wav"
    clip.write_bytes(b"placeholder")
    long_wav = np.zeros(16000 * 30, dtype=np.float32)
    monkeypatch.setattr(hkomi_transcribe, "load_audio", lambda path: long_wav)
    captured = {}

    def fake_transcribe(model, processor, waveforms, **kwargs):
        captured["lengths"] = [len(w) for w in waveforms]
        return [""]

    monkeypatch.setattr(
        eval_fleurs_musan, "transcribe_batch_sorted", fake_transcribe
    )
    result = eval_fleurs_musan.evaluate_musan(
        None,
        None,
        tmp_path,
        limit=100,
        mode="clean",
        device="cpu",
        batch_size=1,
        max_new_tokens=64,
        max_sec=12.0,
    )
    assert captured["lengths"] == [16000 * 12]
    assert result["clips"] == 1
    assert result["audio_minutes"] == pytest.approx(0.2)
