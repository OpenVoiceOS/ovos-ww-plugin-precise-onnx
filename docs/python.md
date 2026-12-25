# Use from Python

<!-- agent-hint
covers: the plugin class, its methods, configuration lookup, errors
source: ovos_ww_plugin_precise_onnx/__init__.py
generated: no
verify: python3 docs/check_examples.py
see: README.md
-->

This page is for code that feeds audio to the plugin without the OpenVoiceOS listener.
The [README](../README.md#example) has a full script.

## Class

```python
from ovos_ww_plugin_precise_onnx import PreciseOnnxHotwordPlugin
```

`PreciseOnnxHotwordPlugin(key_phrase="hey mycroft", config=None)`

`config` is a dictionary with the keys `model`, `sensitivity` and `trigger_level`.
With no `config`, or an empty one, the plugin reads `hotwords.<key_phrase in lower case>` from the OpenVoiceOS configuration.
A key that is absent has its default.

When you pass a `config` with at least one key, `key_phrase` has no effect on the model.
With no `config`, or an empty one, the plugin uses the `model` of the `hotwords` entry that `key_phrase` names, if that entry has one.
See [Models](models.md).

## Methods

| Method | What it does |
| :--- | :--- |
| `update(chunk)` | Takes a chunk of 16-bit PCM bytes and records whether this chunk gives a detection. |
| `found_wake_word()` | Returns `True` for a recorded detection, then clears it. |
| `download_model(url)` | Static method. Downloads the model if it is absent and returns its local path. |

Call `found_wake_word()` after each `update()`.
Each `update()` replaces the result of the call before it.
Each chunk must hold complete 16-bit samples.

## Errors

| Error | Cause |
| :--- | :--- |
| `ValueError` (`Model not found`) | The model path is not a file. |
| `ValueError` (`Invalid onnx model input_shape`) | The model input has another [shape](models.md#model-input). |
| `requests.HTTPError` | The model URL answers with an error status. |

---
[← Prev](detection.md) · [Home](index.md)
