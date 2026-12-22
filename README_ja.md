# hKomi Transcribe JA — Nano JA & Pico JA

[English](README.md) | **日本語** · [音声デモ・ブログ](https://hkomi.com/ja/models/nano-pico-ja/) · [Hugging Face](https://huggingface.co/hKomi) · [X (@hkomi_lab)](https://x.com/hkomi_lab) · [Apache-2.0](LICENSE)

**ネイティブ単語タイムスタンプ**（`80 ms` CTC＋`10 ms` 境界ヘッド）・外部 VAD 不要の低ハルシネーション設計・PyTorch (`transformers`) および Python 不要の GGUF (`transcribe.cpp`) 推論に対応した、Apache-2.0 日本語特化音声認識モデル（**456M** / **281M**）です。追加学習・蒸留データは許容的ライセンスの公開コーパス（`CC0` / `CC BY`）のみを使用しています。

- **456M・281M クラスの高精度：** **Nano JA**（`456M`）は FLEURS テスト CER **3.21%**（`verbatim`、`clean` は `3.20%`；追加学習に `FLEURS train+val` を使用）・`asr-ja-bench` **6.29%**（`clean` は `6.38%` vs. 2.15B 教師 `5.99%`）。**Pico JA**（`281M`、パラメータ −38.3%）も 5データセット加重平均で 456M ベースを上回り（**7.67%** vs. `7.90%`、未学習の感情発話 `JVNV` `12.32% → 6.28%` が牽引）、未学習 `JVNV` では両モデルとも 2.15B 教師を上回ります（**5.33%** / **6.28%** vs. `6.35%`）。
- **GPU・CPU 両対応で高速：** RTX 3090（FLEURS `BS=32`）で **816–872× RT**（Whisper Large v3 比 8.0–8.5× 高速・VRAM 1/3.5–1/3.9）。AMD Ryzen 7 7700X 16T の CPU 推論（GGUF `BS=1`）では **1時間の音声を約2分59秒**（Nano `Q8_0`, 503 MiB）または **約1分52秒**（Pico `Q6_K`, 264 MiB）で処理。
- **静かな非発話耐性とネイティブ字幕：** 学習時の雑音拡張から除外した評価用 MUSAN 100クリップで外部 VAD なしの誤出力 **4–5/100**（ベース `Cohere 2.0-nano` は `10/100`、Whisper / Parakeet は `99–100/100`）。内蔵単語アラインメント（外部アライナー不要）から `.srt` / `.vtt` / カラオケ `.ass` / `.json` を直接書き出し。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pareto-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/pareto-light.png">
  <img alt="オープンウェイト日本語ASR 15モデルのFLEURS JA パレートフロンティア（CER対パラメータ数）" src="assets/pareto-light.png" width="100%">
</picture>

*[`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) をベースに [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) から蒸留した独立コミュニティ公開モデルです。Cohere 社との提携・公式承認はありません。*

---

## クイックスタート

4.68 秒の **CC0-1.0** 日本語テスト音声（[`samples/sample_ja.wav`](samples/sample_ja.wav)）を同梱しているため、クローン直後に精度とネイティブ単語タイムスタンプを検証できます。

### 1. Python CLI (`hkomi-transcribe`)

Python 3.11+ および `transformers >= 5.27.0` が必要です *（既存の `transformers` 4.x 環境を避けるため新規 venv での導入を推奨します）*：

```bash
git clone https://github.com/hkomi-lab/hkomi-transcribe-ja.git
cd hkomi-transcribe-ja
pip install -e .

hkomi-transcribe samples/sample_ja.wav --model nano
# -> 事故、原因の究明は急いでもらいたい
```

ネイティブ単語タイムスタンプから `.srt` / `.vtt` / 単語ハイライト付きカラオケ `.ass` / `.json` を書き出せます *（281M 版は `--model pico` を指定）*：

```bash
hkomi-transcribe samples/sample_ja.wav --model nano --format srt -o sample.srt
hkomi-transcribe samples/sample_ja.wav --model nano --format ass -o sample.ass
hkomi-transcribe samples/sample_ja.wav --model nano --format json -o sample.json
```

### 2. Python ライブラリ

```python
from hkomi_transcribe import export_subtitles, transcribe_file

result = transcribe_file("samples/sample_ja.wav", model="nano")  # または "pico"
print(result.text)
print(export_subtitles(result, "srt"))
```

<details>
<summary><code>transformers</code> を直接呼び出す場合（ラッパー不使用）と <code>pipeline</code> 互換性について</summary>

```python
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "hKomi/hkomi-transcribe-nano-ja"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device).eval()

wav = "samples/sample_ja.wav"  # パス指定時は apply_transcription_request が自動で 16 kHz リサンプル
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

**`transformers.pipeline` について：** PyPI 版 `transformers` `5.27.0`/`5.27.1` の `pipeline("automatic-speech-recognition")` は `cohere_asr_v2` 用デコーダプロンプトを生成しないため失敗します。上記のように `apply_transcription_request` + `model.generate` を直接呼び出してください（`transformers` `main` には対応がマージ済みで次期 `>= 5.28.0` で利用予定）。詳細は [`examples/pytorch_quickstart.py`](examples/pytorch_quickstart.py) と [`examples/word_timestamps_srt.py`](examples/word_timestamps_srt.py) を参照してください。

</details>

### 3. Python 不要のローカル CPU / Metal / CUDA (`transcribe.cpp` GGUF)

標準の [`handy-computer/transcribe.cpp`](https://github.com/handy-computer/transcribe.cpp)（`v0.6.0+`）でそのまま動作します（Linux/Windows は CPU、Apple Silicon は Metal、CMake オプションで CUDA/Vulkan 対応）：

```bash
# ビルド・Nano Q8_0 取得・samples/sample_ja.wav 推論を一括実行
bash examples/gguf_transcribe_cpp.sh
```

または、ビルド済みの `transcribe-cli`（例：`./build/bin/transcribe-cli`）がある場合、`curl` で GGUF を直接取得して実行できます：

```bash
curl -fLO https://huggingface.co/hKomi/hkomi-transcribe-nano-ja-GGUF/resolve/main/hkomi-transcribe-nano-ja-Q8_0.gguf

./build/bin/transcribe-cli -m hkomi-transcribe-nano-ja-Q8_0.gguf \
  -l ja --style verbatim --timestamps word samples/sample_ja.wav
```

---

## モデル一覧

| モデル | パラメータ | FLEURS / 5セット ↓ | MUSAN (VADなし) ↓ | 重み |
|---|---:|---:|---:|---|
| **Nano JA** | 455.9M | **3.21%** / **6.29%** | 5/100 (`11.1 文字/分`) | [PyTorch BF16](https://huggingface.co/hKomi/hkomi-transcribe-nano-ja) (`870 MiB`) · [GGUF](https://huggingface.co/hKomi/hkomi-transcribe-nano-ja-GGUF) (`Q8_0`: `503 MiB`) |
| **Pico JA** | 281.1M | 5.03% / 7.67% | **4/100** (`3.1 文字/分`) | [PyTorch BF16](https://huggingface.co/hKomi/hkomi-transcribe-pico-ja) (`536 MiB`) · [GGUF](https://huggingface.co/hKomi/hkomi-transcribe-pico-ja-GGUF) (`Q6_K`: `264 MiB`) |

*実測速度：RTX 3090 PyTorch BF16（`BS=32`, FLEURS）= Nano `816.0× RT` (`3.14 GiB`)、Pico `872.0× RT` (`2.82 GiB`)；5セット `asr-ja-bench` = Nano `801.1×`、Pico `898.1×`。AMD Ryzen 7 7700X 16T CPU（`BS=1` GGUF）= Nano `Q8_0` `20.1× RT`、Pico `Q6_K` `32.1× RT`。*

---

## ベンチマーク

*デコードモード：`verbatim` はフィラーや言い淀みをそのまま書き起こし、`clean` はフィラーを除去します（上流 Cohere ベースラインの標準設定）。hKomi の追加学習には `FLEURS ja_jp` `train+val` を使用（`test` 分割は評価用に除外）し、MUSAN 評価用 100 クリップは学習時の雑音拡張から除外しています。*

### 日本語5データセット評価（`asr-ja-bench v1.1`）

| モデル | FLEURS ↓ | JSUT ↓ | JVNV ↓ | TEDxJP-10K ↓ | Speech-BSD ↓ | **Pub-Weights ↓** |
|---|---:|---:|---:|---:|---:|---:|
| Cohere 2.0-nano *(base, 456M, clean)* | 3.95% | 6.86% | 12.32% | 9.05% | 5.01% | 7.90% |
| **Nano JA** *(456M, verbatim)* | 3.21% | 6.52% | **5.33%** | 7.95% | 4.57% | 6.29% |
| **Pico JA** *(281M, verbatim)* | 5.03% | 7.97% | 6.28% | 9.37% | 5.77% | 7.67% |
| Cohere 2.0 *(teacher, 2.15B, clean)* | **2.30%** | **5.63%** | 6.35% | **7.83%** | **4.06%** | **5.99%** |

*太字＝各列の最良値。RTX 3090 BF16 greedy、[`third-intelligence/asr-ja-bench`](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) `v1.1`・[`jacer`](https://github.com/third-intelligence/jacer) `v1.2.0` strict（hKomi は `verbatim`、Cohere は `clean`；同条件 `clean` 同士では FLEURS でベース比 `−0.75 pp` [`3.20%` vs. `3.95%`]、Pub-Weights で教師比 `+0.39 pp` [`6.38%` vs. `5.99%`]、Pico `clean` Pub-Weights は `7.76%`）。`FLEURS` `train+val` は hKomi 追加学習に使用（`test` 除外）、他4セット（`JSUT`, `JVNV`, `TEDxJP-10K`, および `Speech-BSD` [`CC BY-NC-SA 4.0`・評価専用]）は未学習ドメイン、`TEDxJP-10K` は取得可能だった `6,246/9,200` 件（`2,954` 件は非公開・削除済み）でのローカル部分再現です。`clean`/`verbatim`・`flex`/`kana`・実測重みの全行は [`eval/results/asr_ja_bench_v1_1.csv`](eval/results/asr_ja_bench_v1_1.csv) を参照してください。*

### GGUF 量子化プリセット（`transcribe.cpp` v0.6.0+）

| プリセット | サイズ ↓ | FLEURS (NFKC) ↓ | MUSAN ↓ | CUDA (`BS=16`) ↑ | CPU (`7700X 16T`) ↑ |
|---|---:|---:|---:|---:|---:|
| **Nano `Q8_0`** *(推奨)* | 503.3 MiB | **3.34%** | 5/100 (`10.0 文字/分`) | 351.5× RT | 20.1× RT |
| Nano `Q5_K_M` *(低誤出力)* | 367.9 MiB | 3.40% | 5/100 (`9.2 文字/分`) | 339.1× RT | 21.8× RT |
| Nano `Q4_K_M` *(高速CPU)* | 319.2 MiB | 3.48% | 5/100 (`36.8 文字/分`) | 346.3× RT | 26.4× RT |
| **Pico `Q6_K`** *(推奨)* | 263.7 MiB | 5.15% | 4/100 (`3.1 文字/分`) | **435.3× RT** | **32.1× RT** |
| Pico `Q5_K_M` *(最小誤出力)* | **244.7 MiB** | 5.21% | **3/100** (`3.0 文字/分`) | 429.0× RT | 31.0× RT |

*太字＝表示プリセット内の最良値。全5ゲート（12,145件 / 19.3時間）で実測：CUDA 全発話は RTX 3090（`BS=16`）、CPU は AMD Ryzen 7 7700X（16T, `BS=1`）。全12プリセットおよび PyTorch BF16 基準値は [`eval/results/gguf_quantization_parity.csv`](eval/results/gguf_quantization_parity.csv) に収録しています。*

**主要オープンウェイト比較：** Nano JA（`456M`）は計測した 2B 未満13モデル中で FLEURS テスト strict CER **1位**（`3.21%` `verbatim` / `3.20%` `clean`、`FLEURS train+val` 追加学習あり；非商用 `KLab-ASR v1.0` `3.24%` や `Haas-ja-v1.0` `3.70%` を上回る）、2B 未満9モデル中で4ドメイン平均も **1位**（`17.75%`）。Pico JA（`281M`）は `1.54B` の Whisper Large v3（`5.20%`, `102×`, `11.05 GiB`, `100/100`）に対し、FLEURS テスト精度・速度（**8.5×**）・VRAM（**1/3.9**）・評価用 MUSAN（**4/100**）のすべてで上回ります。

<details>
<summary>5ゲート全11モデル比較・データ分割注記・評価手順</summary>

RTX 3090 BF16 greedy、同一 NFKC 正規化（[`eval/metrics.py`](eval/metrics.py)）、`BS=32`（`Qwen3-ASR-1.7B-JA` のみ `BS=16`）、外部 VAD なしで計測。全15モデルの FLEURS `jacer` strict 一覧（`Kanaria v1.0` ONNX FP32 を含む）は [`eval/results/fleurs_15models.csv`](eval/results/fleurs_15models.csv)、再現手順は [`eval/README.md`](eval/README.md) を参照してください。

| モデル | パラメータ | FLEURS ↓ | Reazon s0 ↓ | CV22 ↓ | YODAS2 ↓ | **4ドメイン平均 ↓** | 速度 ↑ | MUSAN ↓ |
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

- **データ分割・ドメイン注記：** hKomi の追加学習・蒸留には `FLEURS ja_jp`（`train+val`、`test` 除外）、`Common Voice 22 JA`（`train/dev/other`、`test` 除外）、`YODAS 3.1` / `Emilia-YODAS/JA`（`YODAS2 dev` と同系統の YouTube-CC。バージョン間の動画 ID 重複排除は主張しません）を使用。`ReazonSpeech`（著作権法30条の4に基づくテレビ放送コーパス）は完全除外しています（`ZS` = ゼロショット、`ID` = インドメイン、無印 = 上流非公開）。
- **`asr-ja-bench v1.1` 再現範囲：** 5件中4件は公式全クリップを網羅（計 `15,364/18,318` 件）。`TEDxJP-10K` は `2,954` 件の YouTube 動画が欠損していたため `5.55h / 8.21h` での部分再現です。`Pub-Weights` は公式時間比（`23.38h`）、実測重み（`20.72h`）は Nano JA `6.08%`・Pico JA `7.45%` です。
- **単語タイムスタンプ評価（FLEURS 200発話）：** 両モデルとも `200/200` 正常アラインメント（`80 ms` CTC＋`10 ms` 境界ヘッド；日本語境界の多くは `80 ms` 刻みに整合）。7,857 一致境界における `Cohere 2.0-nano` 比の平均ドリフトは Nano JA `5.4 ms`（`p95 = 10.0 ms`）、Pico JA `22.7 ms`（`p95 = 160.0 ms`）。
- **生データ CSV：** [`asr_ja_bench_v1_1.csv`](eval/results/asr_ja_bench_v1_1.csv) · [`five_gate_comparison.csv`](eval/results/five_gate_comparison.csv) · [`fleurs_15models.csv`](eval/results/fleurs_15models.csv) · [`gguf_quantization_parity.csv`](eval/results/gguf_quantization_parity.csv)

</details>

---

## 学習データとライセンス

追加学習・蒸留に使用した音声は許容的ライセンスの公開コーパス4種に限定し、背景雑音・BGM 拡張もホワイトリスト済みの MUSAN 3ディレクトリのみを使用しました（ReazonSpeech / 著作権法30条の4、`CC-BY-NC`、`CC-BY-SA`、`CC-BY-ND` は不使用）。

| データセット | 範囲 | ライセンス |
|---|---|---|
| [`Amphion/Emilia-Dataset`](https://huggingface.co/datasets/Amphion/Emilia-Dataset) | `Emilia-YODAS/JA` のみ（`CC-BY-NC` の `Emilia` は除外） | `CC-BY-4.0` |
| [`fsicoli/common_voice_22_0`](https://huggingface.co/datasets/fsicoli/common_voice_22_0) | 日本語 `train/dev/other`（`test` 除外） | `CC0-1.0` |
| [`espnet/yodas3.1`](https://huggingface.co/datasets/espnet/yodas3.1) | 日本語サブセット | `CC-BY-4.0`（原音源 `CC-BY-3.0`） |
| [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) | `ja_jp` `train+validation`（`test` 除外） | `CC-BY-4.0` |
| [`MUSAN`](https://www.openslr.org/17/) | `noise/free-sound`, `noise/sound-bible`, `music/rfm`（評価用100件は除外） | `CC-BY-4.0` アーカイブ（原トラック米国 PD / `CC-BY-3.0`） |

コード・重みともに **Apache-2.0** です。ベース／教師モデルの事前学習データの来歴・管理は CohereLabs によります。Apache-2.0 §4(b) 改変表記および MUSAN トラック単位の帰属表記は [`NOTICE`](NOTICE) と [`THIRD_PARTY_ATTRIBUTIONS.md`](THIRD_PARTY_ATTRIBUTIONS.md) を参照してください。

---

## 制限事項

- **テレビ放送音声 (`ReazonSpeech`)：** 著作権法30条の4に基づくテレビ放送コーパスを学習から完全除外しているため、ゼロショットの ReazonSpeech `s0` CER は Nano `11.30%`・Pico `20.53%`（ベース `8.39%`）です（上の5ゲート表を参照）。
- **日本語特化：** ベースモデルの他13言語に対する認識精度は意図的に低下しています（日本語発話中の一般的な英語借用語は保持）。
- **音声長：** 単一パスは `35 秒` 以下。それ以上の音声は `hkomi-transcribe`（自動リサンプル対応）および `examples/pytorch_quickstart.py`（16 kHz 入力）で `audio_chunk_index` により自動チャンク処理されます。
- **言語タグ：** 4 秒未満の短い発話では `language="ja"` の明示指定を推奨します。
- **語彙外バイトフォールバック漢字と単語タイムスタンプ：** 上流 `transformers` `cohere_asr_v2` および `transcribe.cpp` `v0.6.0` では、UTF-8 バイトフォールバックで表現される語彙外漢字（例：`敵`）は全文テキスト（`.txt` / `.json["text"]`）には出力されますが、単語タイムスタンプ配列（`.srt`/`.vtt`/`.ass`）からは省略されます。
- **歌唱ボーカル：** インストゥルメンタル音源で BGM 拡張を行っているため、発話を伴わない歌唱曲では歌詞が出力される場合があります。

---

## リポジトリ構成

| パス | 内容 |
|---|---|
| [`src/hkomi_transcribe/`](src/hkomi_transcribe/) | Python パッケージ・`hkomi-transcribe` CLI（推論＋`.srt`/`.vtt`/カラオケ `.ass`/`.json` 書き出し） |
| [`examples/`](examples/) | 最小実行サンプル（`pytorch_quickstart.py`, `word_timestamps_srt.py`, `gguf_transcribe_cpp.sh`） |
| [`eval/`](eval/) | 評価スクリプト（`eval_asr_ja_bench.py`, `eval_fleurs_musan.py`, `metrics.py`）＋ [`eval/results/`](eval/results/) CSV |
| [`samples/`](samples/) | 即座に検証できる 4.68 秒 CC0-1.0 日本語テスト音声（`sample_ja.wav`） |
| [`space/`](space/) | Hugging Face Spaces / ローカル起動対応の Gradio 5 デモ |
| [`tests/`](tests/) | `pytest` ユニットテスト（CER 計算・字幕/カラオケ出力・音声読み込み・CSV 整合性） |

---

## 引用 (BibTeX)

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
