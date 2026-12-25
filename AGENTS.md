# AGENTS.md

`ovos-ww-plugin-precise-onnx` is an OpenVoiceOS wake word plugin.
It runs Precise-style wake word models with `onnxruntime`.

## Map

| Path | Content |
| :--- | :--- |
| `ovos_ww_plugin_precise_onnx/__init__.py` | `PreciseOnnxHotwordPlugin`: config keys, model download, `update()`, `found_wake_word()`. |
| `ovos_ww_plugin_precise_onnx/inference.py` | `PreciseOnnxEngine` (MFCC and ONNX), `ThresholdDecoder`, `TriggerDetector`. |
| `ovos_ww_plugin_precise_onnx/version.py` | Version. The release workflows write it. |
| `pyproject.toml` | Dependencies, `test` extra and the `opm.wake_word` entry point. |
| `test/test_e2e_listener.py` | End-to-end tests with `ovoscope`. |
| `test/fixtures/` | One WAV file with the wake word and one without it. |
| `docs/` | User pages. Start at `docs/index.md`. |

## Test

`.github/workflows/build_tests.yml` calls the shared `build-tests.yml` of `gh-automations`.
That workflow builds the package, installs the wheel with the `test` extra and runs `pytest test -v`.
It allows prereleases. The local form:

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e ".[test]"
.venv/bin/pytest test -v
```

The tests download the default model, so the first run needs an internet connection.

No workflow runs a linter.
No workflow runs the documentation check. Run it after a change to the code or the pages:

```bash
python3 docs/check_examples.py
```

## Rules

- `hey_mycroft.wav` must give a detection and `command.wav` must give none (`test/test_e2e_listener.py`).
- `.github/workflows/license_check.yml` checks the licenses of the installed dependencies on each pull request to `dev`.
- Do not edit `version.py`. `release_workflow.yml` and `publish_stable.yml` change it.
- A merged pull request to `dev` publishes an alpha release, unless it changes only documentation (`release_workflow.yml`).
- A change to a config key, a default or a public method needs the same change in the pages.
