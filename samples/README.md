# Bundled Sample Audio

| File | Duration | Format | Reference Japanese | Source & License |
|---|---:|---|---|---|
| `sample_ja.wav` | `4.68 s` | 16 kHz mono PCM16 WAV | `事故原因の究明は急いでもらいたい` | Mozilla Common Voice 22.0 Japanese `test` split (`fsicoli/common_voice_22_0`), [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

This clip is the homophone specimen featured on [hkomi.com/models/nano-pico-ja](https://hkomi.com/models/nano-pico-ja/) (`究明` "investigation" vs. `救命` "lifesaving"), converted to 16 kHz mono WAV so it works directly with both `hkomi-transcribe` (PyTorch) and `transcribe-cli` (GGUF / `transcribe.cpp`):

```bash
hkomi-transcribe samples/sample_ja.wav --model nano
# -> 事故、原因の究明は急いでもらいたい
```
