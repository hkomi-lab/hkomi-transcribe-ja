# Evaluation Reproduction Guide

This directory contains the evaluation runners and verified result tables for the hKomi Nano JA and Pico JA Japanese ASR models. Install the evaluation extras from the repository root:

```bash
pip install -e ".[eval]"
```

The extras install `jacer==1.2.0`, `datasets>=3.0.0`, and `huggingface-hub>=0.34.0`. `google/fleurs` downloads directly from Hugging Face Hub; `asr-ja-bench v1.1` (audio/transcripts) and `--musan-dir` require locally reconstructed or downloaded corpora as noted below.

### 60-Second Online Smoke Test (`google/fleurs`)

Verify live inference, CER scoring, and native word-timestamp health on 20 online FLEURS clips with no local data prep:

```bash
python eval/eval_fleurs_musan.py \
  --model hKomi/hkomi-transcribe-nano-ja \
  --limit 20 \
  --check-timestamps 4
```

## 1. asr-ja-bench v1.1

[asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) is maintained by Third Intelligence. Version `v1.1` covers five Japanese test subsets totaling 18,318 clips and 23.38 hours:

| Subset | Upstream corpus | Clips | Published hours |
|---|---|---:|---:|
| `fleurs` | Google FLEURS `ja_jp` test | 650 | 2.36 |
| `jsut` | JSUT basic5000 | 5,000 | 6.78 |
| `jvnv` | JVNV | 1,375 | 3.33 |
| `tedxjp10k` | TEDxJP-10K | 9,200 | 8.21 |
| `speech-bsd` | SpeechBSD (`ja`, test) | 2,093 | 2.70 |
| **Total** | | **18,318** | **23.38** |

### Data and license notes

- The public `third-intelligence/asr-ja-bench` repository at revision `v1.1` contains sample IDs, durations, transcript hashes, and correction patches only — **no audio and no transcripts**. Rebuild the local benchmark with its `rebuild.py` and upstream corpora to produce `<subset>.jsonl` (`id`, `audio`, `text`, `duration`) plus 16 kHz mono FLAC audio, then pass that directory as `--bench-dir`.
- `eval/eval_asr_ja_bench.py` defaults to `--hf-dataset third-intelligence/asr-ja-bench --revision v1.1` when `--bench-dir` is omitted and loads each subset config through `datasets.load_dataset`. That path expects a Hub dataset with `audio` and `text` columns (for example, a rebuilt dataset uploaded to your account).
- **Speech-BSD** is licensed **CC BY-NC-SA 4.0** (`https://creativecommons.org/licenses/by-nc-sa/4.0/`) and is used for **evaluation only** under its non-commercial terms; do not redistribute its audio or transcripts.
- **TEDxJP-10K** v1.1 defines 9,200 utterances, but YouTube availability is a moving target: for our measured runs, **6,246 of 9,200** clips could still be reconstructed, so the table's `tedxjp10k_6246_strict` column reports that available subset (`20.72 h` measured total). The `Pub-Weights (23.38h)` column weights all five subsets by their published v1.1 hours; `Measured-Weighted (20.72h)` weights by the actual measured duration of the evaluated clips.
- Other subsets follow their upstream terms: FLEURS CC BY 4.0, JSUT/JVNV CC BY-SA 4.0, TEDxJP-10K Apache-2.0.

### Running the evaluator

```bash
python eval/eval_asr_ja_bench.py \
  --model hKomi/hkomi-transcribe-nano-ja \
  --mode verbatim \
  --bench-dir asr-ja-bench-v1.1 \
  --batch-size 16 \
  --output eval_out/nano_verbatim.json

# Online Hub dataset path (for a dataset with audio/text columns):
python eval/eval_asr_ja_bench.py \
  --model hKomi/hkomi-transcribe-nano-ja \
  --mode clean \
  --hf-dataset <your-rebuilt-hf-dataset> \
  --revision main
```

The runner decodes greedily in batches sorted by audio length (BF16 on CUDA hardware that supports BF16, FP32 otherwise) and reports per-subset NFKC CER, `jacer` strict/flex/kana CER, `Pub-Weights (23.38h)`, `Measured-Weighted`, measured hours, and `xRT` in JSON.

### Normalization

Two normalization families are reported and are not interchangeable:

- **`jacer v1.2`** (`jacer.cer(refs, hyps, jacer.METRICS)`): Japanese-specific strict, flex, and kana CER metrics. The `eval/results/asr_ja_bench_v1_1.csv` strict columns and all flex/kana columns use `jacer`. Flex and kana results are reported for the hKomi models; Cohere rows leave those cells blank because only strict was collected for them.
- **NFKC CER** (`eval/metrics.py`): NFKC, lowercasing, Japanese/ASCII punctuation and whitespace stripping, then character-level Levenshtein substitutions/deletions/insertions. This is the metric used by `eval_fleurs_musan.py` and the FLEURS / ReazonSpeech / Common Voice 22 / YODAS2 columns of `eval/results/five_gate_comparison.csv`.

## 2. FLEURS, MUSAN non-speech gate, and timestamp health

[`google/fleurs`](https://huggingface.co/datasets/google/fleurs) `ja_jp` `test` (650 clips) is downloaded online by `datasets`:

```bash
python eval/eval_fleurs_musan.py \
  --model hKomi/hkomi-transcribe-nano-ja \
  --mode clean \
  --batch-size 16 \
  --musan-dir /path/to/musan-non-speech \
  --musan-clips 100 \
  --musan-max-sec 12.0 \
  --check-timestamps 8 \
  --output eval_out/nano_fleurs.json
```

- **FLEURS**: reports NFKC CER (plus breakdown), optional `jacer` strict/flex/kana when `jacer` is installed, throughput (`xRT`), and peak CUDA VRAM (`peak_vram_gib`). It loads the Parquet revision (`--revision refs/convert/parquet`, using `ja_jp/test/*.parquet`) by default for `datasets>=4.0` compatibility and decodes audio bytes without requiring `torchcodec`; pass `--revision ""` to use the default Hub revision, and `--limit N` for quick smoke tests.
- **MUSAN non-speech gate (`--musan-dir`)**: pass a local MUSAN root or non-speech directory. Any `speech/` subdirectory is automatically excluded; when both `noise/` and `music/` subdirectories are present, the runner deterministically stratifies half of `--musan-clips` from each (default 50 noise + 50 music). Each clip is capped to `--musan-max-sec 12.0` seconds (the published gate; use `<= 0` for uncapped), decoded with `soundfile`/libsndfile (no M4A), and transcribed with **zero external VAD** using `--musan-max-new-tokens 64`. It reports clips with any non-empty normalized transcript (`hallucinated_clips / clips`) and hallucinated normalized characters per minute of audio (`chars_per_min`). Empty output is the desired result.
- **Timestamp health (`--check-timestamps N`)**: aligns the first `N` FLEURS clips with the native alignment head (`80 ms` CTC + `10 ms` boundary head) and reports word count, monotonicity, non-overlap, in-bounds timing, zero-length words, and mean/p95 word duration in milliseconds.

## 3. Hardware and measurement conditions

- **GPU**: NVIDIA RTX 3090 (24 GB), CUDA with BF16 model weights, greedy decoding (`BS=32` for published `five_gate_comparison.csv` and `fleurs_15models.csv` speeds/VRAM — pass `--batch-size 32` to reproduce; `Qwen3-ASR-1.7B-JA` at `BS=16`; `Kanaria v1.0` in `fleurs_15models.csv` was evaluated as ONNX FP32). In `fleurs_15models.csv`, hKomi rows report `verbatim` strict CER (`3.21%` / `5.03%`; matched `clean` is `3.20%` / `5.08%`) paired with `BS=32` throughput/VRAM/MUSAN from `five_gate_comparison.csv`. Reported `speed_xrt` and `xrt` are `audio_seconds / inference_seconds`; larger is faster.
- **CPU**: AMD Ryzen 7 7700X (16 threads) for the GGUF CPU columns in `eval/results/gguf_quantization_parity.csv`.
- **GGUF CUDA**: `transcribe.cpp` v0.6.0+ with CUDA, batch 16 for `cuda_allspeech_bs16_xrt`; model load times are in milliseconds.
- Timing is single-rig and depends on batch size, sequence lengths, and software versions. Compare rows within a table rather than mixing runs from different machines.
- `eval/results/five_gate_comparison.csv` covers four public Japanese benchmarks plus the MUSAN gate: FLEURS NFKC CER, ReazonSpeech test `s0` CER (with upstream domain tag), Common Voice 22.0 `ja` test CER, YODAS2 dev CER, and their unweighted average (`Avg4_CER`, computed from unrounded per-domain CERs before 2-decimal rounding). Blank `musan_ch_per_min` cells for upstream Cohere models indicate only clip-level counts were recorded in that pass. Each model's training data domain is reported neutrally in `reazonspeech_domain` (`ZS` = zero-shot, `ID` = in-domain per upstream disclosure, `unspecified` = upstream exposure not disclosed).

## 4. Result tables

| File | Contents |
|---|---|
| `eval/results/asr_ja_bench_v1_1.csv` | Cohere 2.0-nano base, hKomi Nano JA (verbatim/clean), hKomi Pico JA (verbatim/clean), Cohere 2.0 teacher across FLEURS, JSUT, JVNV, TEDxJP-10K (6,246/9,200), Speech-BSD, Pub-Weights (23.38 h), Measured-Weighted (20.72 h), and 5-subset xRT. |
| `eval/results/fleurs_15models.csv` | 15 open-weight models on FLEURS `jacer` strict CER, speed, peak VRAM, MUSAN clips (of 100), and license, sorted by CER. |
| `eval/results/five_gate_comparison.csv` | 11-model comparison across FLEURS, ReazonSpeech, CV22 JA, YODAS2 dev, Avg4 CER, FLEURS speed/VRAM, and MUSAN hallucination counts/rates. |
| `eval/results/gguf_quantization_parity.csv` | 12 GGUF presets (6 Nano JA + 6 Pico JA) plus 2 PyTorch BF16 references: sizes, FLEURS/ReazonSpeech/CV22/YODAS2/Avg4 CER, MUSAN, CUDA/CPU xRT, and load times. |
