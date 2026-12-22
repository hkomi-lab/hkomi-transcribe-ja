# hKomi Transcribe JA — Nano JA & Pico JA

**English** | [日本語](README_ja.md) · [Demo & Blog](https://hkomi.com/models/nano-pico-ja/) · [Hugging Face](https://huggingface.co/hKomi) · [X (@hkomi_lab)](https://x.com/hkomi_lab) · [Apache-2.0](LICENSE)

Open-weight Japanese speech recognition models (**456M** and **281M**) with native word timestamps (`80 ms` CTC + `10 ms` boundary head), low non-speech hallucination without external VAD, and drop-in PyTorch (`transformers`) + zero-Python GGUF (`transcribe.cpp`) inference. Fine-tuned and distilled exclusively on permissive public corpora (`CC0` / `CC BY`) under **Apache-2.0**.

- **Accuracy at 456M & 281M:** **Nano JA** (`456M`) hits **3.21%** FLEURS test CER (`verbatim`, `3.20%` `clean`; `FLEURS train+val` used in fine-tuning) and **6.29%** `asr-ja-bench` (`6.38%` `clean` vs. `5.99%` 2.15B teacher); **Pico JA** (`281M`, −38.3% params) outperforms the 456M base on 5-dataset weighted average (**7.67%** vs. `7.90%`, driven by unseen expressive `JVNV` `12.32% → 6.28%`), and both beat the 2.15B teacher on unseen `JVNV` (**5.33%** / **6.28%** vs. `6.35%`).
- **GPU & CPU speed:** **816–872×** real-time on RTX 3090 (FLEURS `BS=32`, 8.0–8.5× faster with 3.5–3.9× less VRAM than Whisper Large v3); on an AMD Ryzen 7 7700X 16T CPU (GGUF `BS=1`), **1 hour of audio takes ~2m 59s** (Nano `Q8_0`, 503 MiB) or **~1m 52s** (Pico `Q6_K`, 264 MiB).
- **Quiet silence & native subtitles:** **4–5/100** hallucinations across 100 held-out MUSAN noise/music clips (disjoint from augmentation, zero VAD; vs. `10/100` for base `Cohere 2.0-nano` and `99–100/100` for Whisper / Parakeet); native word alignment (no separate forced aligner) exports `.srt`, `.vtt`, karaoke `.ass`, and `.json`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pareto-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/pareto-light.png">
  <img alt="FLEURS JA Pareto frontier comparing strict CER versus model parameters across 15 open-weight Japanese ASR models" src="assets/pareto-light.png" width="100%">
</picture>

*Independent community release derived from [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) and distilled from [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0). Not affiliated with or endorsed by Cohere.*

---

## Quickstart

A 4.68 s **CC0-1.0** Japanese test clip ([`samples/sample_ja.wav`](samples/sample_ja.wav)) is bundled so you can verify accuracy and native word timestamps immediately.

### 1. Python CLI (`hkomi-transcribe`)

Requires Python 3.11+ and `transformers >= 5.27.0` *(recommended: install in a fresh virtual environment)*:

```bash
git clone https://github.com/hkomi-lab/hkomi-transcribe-ja.git
cd hkomi-transcribe-ja
pip install -e .

hkomi-transcribe samples/sample_ja.wav --model nano
# -> 事故、原因の究明は急いでもらいたい
```

Export native word timestamps directly to `.srt`, `.vtt`, word-highlighted karaoke `.ass`, or `.json` *(pass `--model pico` for the 281M variant)*:

```bash
hkomi-transcribe samples/sample_ja.wav --model nano --format srt -o sample.srt
hkomi-transcribe samples/sample_ja.wav --model nano --format ass -o sample.ass
hkomi-transcribe samples/sample_ja.wav --model nano --format json -o sample.json
```

### 2. Python Library

```python
from hkomi_transcribe import export_subtitles, transcribe_file

result = transcribe_file("samples/sample_ja.wav", model="nano")  # or "pico"
print(result.text)
print(export_subtitles(result, "srt"))
```

<details>
<summary>Using raw <code>transformers</code> directly (no wrapper) &amp; <code>pipeline</code> note</summary>

```python
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "hKomi/hkomi-transcribe-nano-ja"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device).eval()

wav = "samples/sample_ja.wav"  # path or 16 kHz mono float32 array (apply_transcription_request resamples paths)
inputs = processor.apply_transcription_request(wav, language="ja", transcript_mode="verbatim")
chunk_index = inputs.get("audio_chunk_index")
moved = {
    k: (v.to(device, dtype=model.dtype) if torch.is_floating_point(v) else v.to(device))
    if torch.is_tensor(v) else v
    for k, v in inputs.items()
}

with torch.inference_mode():
    generated = model.generate(**moved)

print(processor.decode(generated, skip_special_tokens=True, audio_chunk_index=chunk_index)[0])
```

**`transformers.pipeline` note:** In PyPI `transformers` `5.27.0`/`5.27.1`, `pipeline("automatic-speech-recognition")` does not yet supply the `cohere_asr_v2` decoder prompt and will fail; call `apply_transcription_request` + `model.generate` directly. Upstream `pipeline` support is merged on `transformers` `main` (`>= 5.28.0`). See [`examples/pytorch_quickstart.py`](examples/pytorch_quickstart.py) and [`examples/word_timestamps_srt.py`](examples/word_timestamps_srt.py).

</details>

### 3. Zero-Python Local CPU / Metal / CUDA (`transcribe.cpp` GGUF)

Runs out-of-the-box with [`handy-computer/transcribe.cpp`](https://github.com/handy-computer/transcribe.cpp) (`v0.6.0+`) — CPU on Linux/Windows, Metal on Apple Silicon, or CUDA/Vulkan via CMake flags:

```bash
# One-command build, download (Nano Q8_0), and run on samples/sample_ja.wav
bash examples/gguf_transcribe_cpp.sh
```

Or, with an existing `transcribe-cli` build (e.g. `./build/bin/transcribe-cli`), download a GGUF file directly with `curl`:

```bash
curl -fLO https://huggingface.co/hKomi/hkomi-transcribe-nano-ja-GGUF/resolve/main/hkomi-transcribe-nano-ja-Q8_0.gguf

./build/bin/transcribe-cli -m hkomi-transcribe-nano-ja-Q8_0.gguf \
  -l ja --style verbatim --timestamps word samples/sample_ja.wav
```

---

## Models

| Model | Params | FLEURS / 5-Dataset ↓ | MUSAN (no VAD) ↓ | Weights |
|---|---:|---:|---:|---|
| **Nano JA** | 455.9M | **3.21%** / **6.29%** | 5/100 (`11.1 ch/m`) | [PyTorch BF16](https://huggingface.co/hKomi/hkomi-transcribe-nano-ja) (`870 MiB`) · [GGUF](https://huggingface.co/hKomi/hkomi-transcribe-nano-ja-GGUF) (`Q8_0`: `503 MiB`) |
| **Pico JA** | 281.1M | 5.03% / 7.67% | **4/100** (`3.1 ch/m`) | [PyTorch BF16](https://huggingface.co/hKomi/hkomi-transcribe-pico-ja) (`536 MiB`) · [GGUF](https://huggingface.co/hKomi/hkomi-transcribe-pico-ja-GGUF) (`Q6_K`: `264 MiB`) |

*Speed: RTX 3090 PyTorch BF16 (`BS=32`, FLEURS) = `816.0× RT` (Nano, `3.14 GiB`), `872.0× RT` (Pico, `2.82 GiB`); 5-subset `asr-ja-bench` = `801.1×` (Nano), `898.1×` (Pico); AMD Ryzen 7 7700X 16T CPU (`BS=1` GGUF) = `20.1× RT` (Nano `Q8_0`), `32.1× RT` (Pico `Q6_K`).*

---

## Benchmarks

*Decoding modes: `verbatim` preserves spoken fillers/disfluencies; `clean` omits fillers (default for upstream Cohere baselines). `FLEURS ja_jp` `train+val` was used in hKomi fine-tuning (`test` split held out); the 100 MUSAN eval clips are disjoint from training augmentation.*

### 5-Dataset Japanese Suite (`asr-ja-bench v1.1`)

| Model | FLEURS ↓ | JSUT ↓ | JVNV ↓ | TEDxJP-10K ↓ | Speech-BSD ↓ | **Pub-Weights ↓** |
|---|---:|---:|---:|---:|---:|---:|
| Cohere 2.0-nano *(base, 456M, clean)* | 3.95% | 6.86% | 12.32% | 9.05% | 5.01% | 7.90% |
| **Nano JA** *(456M, verbatim)* | 3.21% | 6.52% | **5.33%** | 7.95% | 4.57% | 6.29% |
| **Pico JA** *(281M, verbatim)* | 5.03% | 7.97% | 6.28% | 9.37% | 5.77% | 7.67% |
| Cohere 2.0 *(teacher, 2.15B, clean)* | **2.30%** | **5.63%** | 6.35% | **7.83%** | **4.06%** | **5.99%** |

*Bold = best in column. RTX 3090 BF16 greedy, [`jacer`](https://github.com/third-intelligence/jacer) `v1.2.0` strict on [`third-intelligence/asr-ja-bench`](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) `v1.1` (hKomi shown in `verbatim`, Cohere in `clean`; matched `clean`-vs-`clean` gap on FLEURS is `−0.75 pp` vs. base [`3.20%` vs. `3.95%`] and `+0.39 pp` vs. teacher on Pub-Weights [`6.38%` vs. `5.99%`], Pico `clean` Pub-Weights is `7.76%`). `FLEURS` `train+val` was in hKomi fine-tuning (`test` held out); four subsets (`JSUT`, `JVNV`, `TEDxJP-10K`, and `Speech-BSD` [`CC BY-NC-SA 4.0`, eval-only]) are unseen out-of-domain; `TEDxJP-10K` covers `6,246/9,200` available YouTube clips (`2,954` unavailable). Full `clean`/`verbatim`, `flex`/`kana`, and `Measured-Weighted` rows in [`eval/results/asr_ja_bench_v1_1.csv`](eval/results/asr_ja_bench_v1_1.csv).*

### GGUF Presets (`transcribe.cpp` v0.6.0+)

| Preset | Size ↓ | FLEURS (NFKC) ↓ | MUSAN ↓ | CUDA (`BS=16`) ↑ | CPU (`7700X 16T`) ↑ |
|---|---:|---:|---:|---:|---:|
| **Nano `Q8_0`** *(default)* | 503.3 MiB | **3.34%** | 5/100 (`10.0 ch/m`) | 351.5× RT | 20.1× RT |
| Nano `Q5_K_M` *(quiet)* | 367.9 MiB | 3.40% | 5/100 (`9.2 ch/m`) | 339.1× RT | 21.8× RT |
| Nano `Q4_K_M` *(fast CPU)* | 319.2 MiB | 3.48% | 5/100 (`36.8 ch/m`) | 346.3× RT | 26.4× RT |
| **Pico `Q6_K`** *(default)* | 263.7 MiB | 5.15% | 4/100 (`3.1 ch/m`) | **435.3× RT** | **32.1× RT** |
| Pico `Q5_K_M` *(cleanest)* | **244.7 MiB** | 5.21% | **3/100** (`3.0 ch/m`) | 429.0× RT | 31.0× RT |

*Bold = best among shown presets. Measured across all 5 public test gates (12,145 clips / 19.3h): all-speech CUDA on RTX 3090 (`BS=16`) and CPU on AMD Ryzen 7 7700X (16T, `BS=1`). All 12 presets + PyTorch BF16 references in [`eval/results/gguf_quantization_parity.csv`](eval/results/gguf_quantization_parity.csv).*

**Against open-weight baselines:** Nano JA (`456M`) ranks #1 on FLEURS test strict CER (`3.21%` `verbatim` / `3.20%` `clean`; `FLEURS train+val` in fine-tuning) among all 13 tested `<2B` models (ahead of non-commercial `KLab-ASR v1.0` `3.24%` and `Haas-ja-v1.0` `3.70%`) and #1 on 4-domain average (`17.75%`) among all 9 tested `<2B` models. Pico JA (`281M`) outperforms `1.54B` Whisper Large v3 (`5.20%`, `102×`, `11.05 GiB`, `100/100`) on FLEURS test at **8.5×** the speed, **3.9×** less VRAM, and **4/100** held-out MUSAN hallucinations.

<details>
<summary>Full 5-Gate 11-model comparison, domain splits &amp; methodology</summary>

Evaluated on RTX 3090 BF16 greedy with identical NFKC normalization ([`eval/metrics.py`](eval/metrics.py)), `BS=32` (`Qwen3-ASR-1.7B-JA` at `BS=16`), zero external VAD. For all 15 open-weight models on FLEURS `jacer` strict CER (including `Kanaria v1.0` ONNX FP32), see [`eval/results/fleurs_15models.csv`](eval/results/fleurs_15models.csv). Reproduction guide: [`eval/README.md`](eval/README.md).

| Model | Params | FLEURS ↓ | Reazon s0 ↓ | CV22 ↓ | YODAS2 ↓ | **Avg4 ↓** | Speed ↑ | MUSAN ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [**Nano JA**](https://huggingface.co/hKomi/hkomi-transcribe-nano-ja) *(clean)* | 456M | 3.33% | 11.30% *(ZS)* | 17.39% | 38.98% | 17.75% | 816× | 5/100 |
| [**Pico JA**](https://huggingface.co/hKomi/hkomi-transcribe-pico-ja) *(clean)* | 281M | 5.13% | 20.53% *(ZS)* | 18.81% | 36.64% | 20.28% | **872×** | **4/100** |
| [Cohere 2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) *(base)* | 456M | 4.22% | 8.39% | 19.38% | 40.07% | 18.02% | 847× | 10/100 |
| [Cohere 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) *(teacher)* | 2.15B | **2.33%** | 6.84% | **16.67%** | 38.72% | **16.14%** | 385× | 7/100 |
| [Parakeet 0.6B JA](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja) | 623M | 5.94% | 10.40% *(ID)* | 18.63% | 37.69% | 18.17% | 779× | 99/100 |
| [Whisper Large v3](https://huggingface.co/openai/whisper-large-v3) | 1.54B | 5.45% | 14.62% *(ZS)* | 21.68% | **31.31%** | 18.27% | 102× | 100/100 |
| [ReazonSpeech v2](https://huggingface.co/reazon-research/reazonspeech-nemo-v2) | 619M | 6.65% | **4.83%** *(ID)* | 21.93% | 41.49% | 18.72% | 579× | 44/100 |
| [Kotoba-Whisper v2](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0) | 756M | 6.97% | 11.78% *(ID)* | 21.73% | 37.14% | 19.41% | 246× | 100/100 |
| [Whisper v3 Turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | 809M | 5.48% | 11.50% *(ZS)* | 24.48% | 42.92% | 21.10% | 205× | 100/100 |
| [Qwen3-ASR 1.7B-JA](https://huggingface.co/neosophie/Qwen3-ASR-1.7B-JA) | 2.04B | 5.06% | 24.22% | 21.74% | 39.05% | 22.52% | 162× | 97/100 |
| [Qwen3-ASR 0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | 782M | 8.61% | 29.72% *(ZS)* | 24.50% | 42.58% | 26.35% | 261× | 79/100 |

- **Domain & split disclosures:** hKomi training included `FLEURS ja_jp` (`train+val`; official `test` held out), `Common Voice 22 JA` (`train/dev/other`; official `test` held out), and `YODAS 3.1` / `Emilia-YODAS/JA` (same YouTube-CC family as `YODAS2 dev`; no cross-version video-ID deduplication claimed). `ReazonSpeech` (Article 30-4 TV broadcast) was strictly excluded from hKomi training (`ZS` = zero-shot, `ID` = in-domain, untagged = unspecified upstream exposure).
- **`asr-ja-bench v1.1` scope:** 4 of 5 subsets cover 100% of official clips (`15,364/18,318` total); `2,954` `TEDxJP-10K` YouTube clips were unavailable at download time (`5.55h / 8.21h`). `Pub-Weights` weights by official v1.1 hours (`23.38h`); `Measured-Weighted` (`20.72h`) is `6.08%` for Nano JA and `7.45%` for Pico JA.
- **Word-timestamp gate (200 FLEURS clips):** `200/200` valid alignments for both models (`80 ms` CTC + `10 ms` boundary head; Japanese boundaries mostly snap to `80 ms` steps); mean drift vs. `Cohere 2.0-nano` across 7,857 matched boundaries is `5.4 ms` (`p95 = 10.0 ms`) for Nano JA and `22.7 ms` (`p95 = 160.0 ms`) for Pico JA.
- **Raw CSVs:** [`asr_ja_bench_v1_1.csv`](eval/results/asr_ja_bench_v1_1.csv) · [`five_gate_comparison.csv`](eval/results/five_gate_comparison.csv) · [`fleurs_15models.csv`](eval/results/fleurs_15models.csv) · [`gguf_quantization_parity.csv`](eval/results/gguf_quantization_parity.csv)

</details>

---

## Training Data & License

Training speech was restricted to four permissive public datasets and background augmentation was folder-whitelisted to three MUSAN directories (excluding ReazonSpeech / Article 30-4, `CC-BY-NC`, `CC-BY-SA`, and `CC-BY-ND`).

| Dataset | Scope | License |
|---|---|---|
| [`Amphion/Emilia-Dataset`](https://huggingface.co/datasets/Amphion/Emilia-Dataset) | `Emilia-YODAS/JA` only (excludes `CC-BY-NC` `Emilia`) | `CC-BY-4.0` |
| [`fsicoli/common_voice_22_0`](https://huggingface.co/datasets/fsicoli/common_voice_22_0) | Japanese `train/dev/other` (`test` held out) | `CC0-1.0` |
| [`espnet/yodas3.1`](https://huggingface.co/datasets/espnet/yodas3.1) | Japanese subset | `CC-BY-4.0` (source audio `CC-BY-3.0`) |
| [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) | `ja_jp` `train+validation` (`test` held out) | `CC-BY-4.0` |
| [`MUSAN`](https://www.openslr.org/17/) | `noise/free-sound`, `noise/sound-bible`, `music/rfm` (100 eval clips held out) | `CC-BY-4.0` archive (track-level US PD / `CC-BY-3.0`) |

Code and weights are **Apache-2.0**. Upstream pretraining provenance of the base and teacher models is governed by CohereLabs; see [`NOTICE`](NOTICE) and [`THIRD_PARTY_ATTRIBUTIONS.md`](THIRD_PARTY_ATTRIBUTIONS.md) for Apache-2.0 §4(b) modification notices and track-level MUSAN attributions.

---

## Limitations

- **Broadcast TV (`ReazonSpeech`):** Because Article 30-4 TV broadcast data was strictly excluded from training, zero-shot ReazonSpeech `s0` CER is `11.30%` (Nano) and `20.53%` (Pico) vs. `8.39%` for the base model (see the full 5-gate table above).
- **Japanese-specialized:** Accuracy on the base model's other 13 languages is intentionally degraded (common English loanwords in Japanese speech are retained).
- **Clip length:** Single-pass decoding handles `≤ 35 s`; longer audio is automatically chunked via `audio_chunk_index` in `hkomi-transcribe` (auto-resamples) and `examples/pytorch_quickstart.py` (16 kHz input).
- **Language tag:** Pass `language="ja"` explicitly for best accuracy on short (`< 4 s`) clips.
- **Byte-fallback (OOV) kanji in word timestamps:** Upstream `transformers` `cohere_asr_v2` alignment and `transcribe.cpp` `v0.6.0` keep multi-token UTF-8 byte-fallback kanji (e.g., `敵`) intact in full transcripts (`.txt` / `.json["text"]`), but omit them from per-word timestamp chunks (`.srt`/`.vtt`/`.ass`).
- **Singing vocals:** Instrumental BGM augmentation was used during training; non-speech vocal music tracks may occasionally produce lyric emissions.

---

## Repository Layout

| Path | Contents |
|---|---|
| [`src/hkomi_transcribe/`](src/hkomi_transcribe/) | Python package & `hkomi-transcribe` CLI (inference + `.srt`/`.vtt`/karaoke `.ass`/`.json` exporters) |
| [`examples/`](examples/) | Minimal runnable scripts (`pytorch_quickstart.py`, `word_timestamps_srt.py`, `gguf_transcribe_cpp.sh`) |
| [`eval/`](eval/) | Evaluation runners (`eval_asr_ja_bench.py`, `eval_fleurs_musan.py`, `metrics.py`) + [`eval/results/`](eval/results/) CSVs |
| [`samples/`](samples/) | Bundled 4.68 s CC0-1.0 Japanese test clip (`sample_ja.wav`) |
| [`space/`](space/) | Gradio 5 web demo ready for Hugging Face Spaces or local launch |
| [`tests/`](tests/) | Unit tests (`pytest`) for CER metrics, subtitle/karaoke timing, audio loading, and CSV integrity |

---

## Citation

```bibtex
@misc{hkomi2026nanoja,
  title  = {hkomi-transcribe-nano-ja: Permissively Distilled {Japanese} {ASR} with Native Word Timestamps},
  author = {{hKomi}},
  year   = {2026},
  url    = {https://huggingface.co/hKomi/hkomi-transcribe-nano-ja}
}

@misc{hkomi2026picoja,
  title  = {hkomi-transcribe-pico-ja: {281M} Pruned and Distilled {Japanese} {ASR} with Native Word Timestamps},
  author = {{hKomi}},
  year   = {2026},
  url    = {https://huggingface.co/hKomi/hkomi-transcribe-pico-ja}
}
```
