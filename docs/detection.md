# Detection

<!-- agent-hint
covers: audio format, detection steps, sensitivity, trigger_level, chunk size, countdown after a detection
source: ovos_ww_plugin_precise_onnx/inference.py, ovos_ww_plugin_precise_onnx/__init__.py
generated: no
verify: python3 docs/check_examples.py
see: docs/python.md
-->

This page says how audio becomes a detection, so that you can tune the two settings.

## Steps

The input is 16 kHz, 16-bit signed, mono PCM audio.
Each call of `update()` takes one chunk of that audio.

```mermaid
flowchart LR
    A[audio chunk] --> B[MFCC features] --> C[ONNX model] --> D[calibrated score] --> E[counter] --> F[detection]
```

The plugin runs the model one time for each call, for a short chunk and for a long chunk.

## Settings

A call is active when its score is greater than `1 - sensitivity`.
The score is the model output after a fixed calibration step.

The detector keeps a counter:

- An active call adds 1.
- A call that is not active subtracts 1. The counter does not go below 0.
- A detection occurs when the counter is greater than `trigger_level`.

With the default `trigger_level` of `3`, a detection needs at least 4 active calls.

| Change | Result |
| :--- | :--- |
| Higher `sensitivity` | More calls are active: more detections, also more false ones. |
| Higher `trigger_level` | A detection needs more active calls. |

## Chunk size

The counter counts calls, not seconds.
The audio that 4 calls hold depends on the chunk size:

| Chunk (bytes) | Audio in one chunk (ms) | Audio in 4 chunks (ms) |
| :--- | :--- | :--- |
| `1600` | `50` | `200` |
| `4096` | `128` | `512` |

The microphone base class of `ovos-plugin-manager` sets chunks of 4096 bytes by default.
The same audio can give a detection with short chunks and none with long chunks.
[Issue #30](https://github.com/OpenVoiceOS/ovos-ww-plugin-precise-onnx/issues/30) holds the measurements.

## After a detection

The detector starts a countdown of 8 calls.
It gives no detection during the countdown.
An active call in the first 7 calls of the countdown starts it again.

`found_wake_word()` also clears the audio and feature buffers.
It does not stop the countdown.

---
[← Prev](models.md) · [Home](index.md) · [Next →](python.md)
