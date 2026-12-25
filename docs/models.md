# Models

<!-- agent-hint
covers: model selection, download cache, model input shape, community models
source: ovos_ww_plugin_precise_onnx/__init__.py, ovos_ww_plugin_precise_onnx/inference.py
generated: no
verify: python3 docs/check_examples.py
see: docs/detection.md
-->

This page says which model file the plugin loads and what a model must look like.

## Select a model

Set `model` in the `hotwords` entry of your wake word.
The value is a path to a local file or a URL.

```json
{
  "listener": {
    "wake_word": "my_wake_word"
  },
  "hotwords": {
    "my_wake_word": {
      "module": "ovos-ww-plugin-precise-onnx",
      "model": "~/models/my_wake_word.onnx",
      "listen": true
    }
  }
}
```

- A value that starts with `http` is a URL. The plugin downloads the file.
- Any other value is a path. The plugin expands `~`.

When the merged configuration of the entry has no `model` key, the plugin uses the `hey_mycroft` ONNX model.
OpenVoiceOS merges your entry with a default entry of the same name, if there is one.
Always set `model` in a `hey_mycroft` entry.
The default entry can name a `.tflite` file, which this plugin cannot load.

## Downloads

The plugin stores a downloaded model in `$XDG_DATA_HOME/precise-onnx/`.
The default of that folder is `~/.local/share/precise-onnx/`.
The file name is the last part of the URL.

The plugin does not download a file that is in the folder.
Two URLs that end in the same file name use the same file.
To get the file again, delete it from the folder.

## Community models

[precise-lite-models](https://github.com/OpenVoiceOS/precise-lite-models) holds pre-trained models.
Its `wakewords` folder has one folder for each language code, and a `sounds` folder.
Use the files that end in `.onnx`.
The README of that repository has a table of model training data.

To use one in the URL form, take the raw file link:

```text
https://github.com/OpenVoiceOS/precise-lite-models/raw/master/wakewords/en/hey_mycroft.onnx
```

## Model input

The plugin reads the input shape when it loads a model.
It accepts only a model that takes `(batch, frames, coefficients)` with these values:

| Property | Value |
| :--- | :--- |
| Sample rate (Hz) | `16000` |
| Audio in the feature buffer (s) | `1.5` |
| Analysis window (s) | `0.1` |
| Step between windows (s) | `0.05` |
| `frames` | `29` |
| `coefficients` (MFCC) | `13` |

A model with another number of frames or coefficients raises `ValueError`.
The plugin takes the score from the first value of the first model output.
It runs the model on the CPU.

---
[← Prev](index.md) · [Home](index.md) · [Next →](detection.md)
