# ovos-ww-plugin-precise-onnx

<!-- agent-hint
covers: what the plugin does, install, mycroft.conf block, config keys, Python example, credits
source: ovos_ww_plugin_precise_onnx/__init__.py, pyproject.toml, test/test_e2e_listener.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://openvoiceos.org) wake word plugin listens for a wake word in microphone audio.
It runs Precise-style wake word models with `onnxruntime`.
The model file sets the phrase that the plugin detects.

## Install

```bash
uv pip install --prerelease=allow ovos-ww-plugin-precise-onnx
```

The stable release 0.1.0 does not apply `sensitivity` or `trigger_level`, so install a prerelease.
Run the command in the environment that runs OpenVoiceOS, then restart OpenVoiceOS.
The first load of a model URL needs an internet connection.

## Configuration

Add the plugin to the `hotwords` section of `mycroft.conf`.

```json
{
  "listener": {
    "wake_word": "hey_mycroft"
  },
  "hotwords": {
    "hey_mycroft": {
      "module": "ovos-ww-plugin-precise-onnx",
      "model": "https://github.com/OpenVoiceOS/precise-lite-models/raw/master/wakewords/en/hey_mycroft.onnx",
      "trigger_level": 3,
      "sensitivity": 0.5,
      "listen": true
    }
  }
}
```

The listener reads `listen`: `true` makes a detection start a voice command.
Keep `model` in the `hey_mycroft` entry.
OpenVoiceOS merges the entry with its default configuration, which can name a `.tflite` model that this plugin cannot load.
The plugin reads these keys:

| Key | Default | Effect |
| :--- | :--- | :--- |
| `model` | `https://github.com/OpenVoiceOS/precise-lite-models/raw/master/wakewords/en/hey_mycroft.onnx` | Path or URL of the ONNX model. |
| `sensitivity` | `0.5` | A higher value gives more detections, also more false ones. |
| `trigger_level` | `3` | A higher value needs a longer match. |

The number of audio chunks decides a detection, so the chunk size changes the sensitivity.
See [issue #30](https://github.com/OpenVoiceOS/ovos-ww-plugin-precise-onnx/issues/30) and [Detection](docs/detection.md).

## Example

Run this script in the root of a clone of this repository.

```python
import wave

from ovos_ww_plugin_precise_onnx import PreciseOnnxHotwordPlugin

plugin = PreciseOnnxHotwordPlugin("hey mycroft", config={"sensitivity": 0.5, "trigger_level": 3})

with wave.open("test/fixtures/hey_mycroft.wav", "rb") as wav:  # 16 kHz, 16-bit, mono
    while chunk := wav.readframes(plugin.engine.hop_samples):
        plugin.update(chunk)
        if plugin.found_wake_word():
            print("wake word detected")
            break
```

The test suite asserts a detection for this file and these settings.

```text
wake word detected
```

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Models](docs/models.md) | Model files, downloads, community models and the model input shape. |
| [Detection](docs/detection.md) | The detection steps and how to tune them. |
| [Use from Python](docs/python.md) | The class, its methods and its errors. |
| [Wake word plugins](https://openvoiceos.github.io/beta-technical-manual/wake-word-plugins/) | The OpenVoiceOS technical manual page on wake word engines and their configuration. |

## Related projects

- [precise-lite-models](https://github.com/OpenVoiceOS/precise-lite-models): pre-trained and community wake word models.
- [ovos-plugin-manager](https://github.com/OpenVoiceOS/ovos-plugin-manager): loads this plugin.
- [ovos-dinkum-listener](https://github.com/OpenVoiceOS/ovos-dinkum-listener): the listener service that uses wake word plugins.

## Credits

Developed by [TigreGótico](https://tigregotico.pt) for
[OpenVoiceOS](https://openvoiceos.org).

[![NGI0 Commons Fund](./ngi.png)](https://nlnet.nl/project/OpenVoiceOS)

This project was funded through the [NGI0 Commons Fund](https://nlnet.nl/commonsfund),
a fund established by [NLnet](https://nlnet.nl) with financial support from the
European Commission's [Next Generation Internet](https://ngi.eu) programme, under
the aegis of [DG Communications Networks, Content and Technology](https://commission.europa.eu/about-european-commission/departments-and-executive-agencies/communications-networks-content-and-technology_en)
under grant agreement No [101135429](https://cordis.europa.eu/project/id/101135429).

## License

[Apache License 2.0](LICENSE).
