---
title: "hKomi Transcribe JA (Nano & Pico)"
sdk: gradio
sdk_version: 5.23.0
app_file: app.py
license: apache-2.0
suggested_hardware: zero-a10g
---

# hKomi Transcribe JA (Nano & Pico)

Interactive Japanese speech recognition demo for **hKomi Nano JA** (`456M`, highest accuracy) and **hKomi Pico JA** (`281M`, fastest / smallest), with native 10 ms word timestamps and `.srt`, karaoke `.ass`, and `.json` exports.

- Models and GGUF presets: [huggingface.co/hKomi](https://huggingface.co/hKomi)
- Model guide: [hkomi.com/models/nano-pico-ja](https://hkomi.com/models/nano-pico-ja/)
- Source and CLI: [github.com/hkomi-lab/hkomi-transcribe-ja](https://github.com/hkomi-lab/hkomi-transcribe-ja)

## Running locally

Hugging Face Spaces installs the `sdk_version: 5.23.0` Gradio release automatically. For a local run, install the Space dependencies plus a matching Gradio 5 release:

```bash
cd space
pip install -r requirements.txt "gradio>=5.0.0,<6.0.0"
python app.py
```
