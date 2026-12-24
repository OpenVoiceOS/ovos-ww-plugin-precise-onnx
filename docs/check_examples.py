"""Compare the tables and examples of the pages with the source files.

Reads the source as text and AST. Imports the standard library only.
"""
import ast
import json
import math
import re
import sys
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python < 3.11
    tomllib = None

ROOT = Path(__file__).resolve().parent.parent
FAILURES = []
COUNT = [0]


def check(name, found, expected):
    COUNT[0] += 1
    ok = found == expected
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {found!r}")
    if not ok:
        print(f"     source says: {expected!r}")
        FAILURES.append(name)


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def rows(page, header):
    """Rows of the table whose first header cell is `header`, without backticks."""
    lines = read(page).splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(f"| {header} |")), None)
    if start is None:
        return []
    out = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        out.append([cell.strip().replace("`", "") for cell in line.strip("|").split("|")])
    return out


def functions(tree, class_name):
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    return {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}


def attribute(func, name):
    """Literal value assigned to `name` or `self.name` inside `func`."""
    for node in ast.walk(func):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if getattr(target, "attr", getattr(target, "id", None)) == name:
                return ast.literal_eval(node.value)
    raise KeyError(name)


def argument_default(func, name):
    args = func.args.args
    defaults = dict(zip([a.arg for a in args[-len(func.args.defaults):]], func.args.defaults))
    return ast.literal_eval(defaults[name])


plugin_source = read("ovos_ww_plugin_precise_onnx/__init__.py")
plugin = functions(ast.parse(plugin_source), "PreciseOnnxHotwordPlugin")
inference_tree = ast.parse(read("ovos_ww_plugin_precise_onnx/inference.py"))
engine = functions(inference_tree, "PreciseOnnxEngine")
detector = functions(inference_tree, "TriggerDetector")

# config keys and defaults
init = plugin["__init__"]
keys = {}
for node in ast.walk(init):
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "self.config.get":
        key = ast.literal_eval(node.args[0])
        default = node.args[1]
        keys[key] = (attribute(init, default.id) if isinstance(default, ast.Name)
                     else ast.literal_eval(default))
table = {row[0]: row[1] for row in rows("README.md", "Key")}
check("README key table", table, {k: str(v) for k, v in keys.items()})
check("README default model in models.md", keys["model"] in read("docs/models.md"), True)

# entry point and configuration blocks
pyproject = read("pyproject.toml")
if tomllib:
    project = tomllib.loads(pyproject)["project"]
    entry_points = list(project["entry-points"]["opm.wake_word"])
else:
    entry_points = re.findall(r'opm\.wake_word"\]\n([\w-]+) =', pyproject)
for page in ("README.md", "docs/models.md"):
    for block in re.findall(r"```json\n(.*?)```", read(page), re.S):
        for name, entry in json.loads(block)["hotwords"].items():
            check(f"{page} {name} module", [entry["module"]], entry_points)
            check(f"{page} {name} unknown keys",
                  sorted(set(entry) - set(keys) - {"module", "listen"}), [])
            for key in ("sensitivity", "trigger_level"):
                if key in entry:
                    check(f"{page} {name} {key}", entry[key], keys[key])

# model input
rate = argument_default(engine["__init__"], "sample_rate")
buffer_t = attribute(engine["__init__"], "buffer_t")
window_t = attribute(engine["__init__"], "window_t")
hop_t = attribute(engine["__init__"], "hop_t")
hop = int(rate * hop_t + 0.5)
window = int(rate * window_t + 0.5)
buffered = hop * (int(rate * buffer_t + 0.5) // hop)
frames = 1 + math.floor((buffered - window) / hop)
check("models.md input table", [row[1] for row in rows("docs/models.md", "Property")],
      [str(v) for v in (rate, buffer_t, window_t, hop_t, frames, attribute(engine["__init__"], "n_mfcc"))])

# detection
detection = read("docs/detection.md")
level = keys["trigger_level"]
calls = level + 1
check("detection.md minimum active calls",
      f"`trigger_level` of `{level}`, a detection needs at least {calls} active calls" in detection, True)
check("detection.md sample rate", f"{rate // 1000} kHz" in detection, True)
chunk_rows = rows("docs/detection.md", "Chunk (bytes)")
check("detection.md chunk table rows", len(chunk_rows), 2)
for size, one, many in chunk_rows:
    ms = int(size) // 2 * 1000 // rate
    check(f"detection.md {size} byte chunk", (one, many), (str(ms), str(ms * calls)))
chunk_size = next(ast.literal_eval(k.value) for n in ast.walk(engine["__init__"])
                  if isinstance(n, ast.Call) and ast.unparse(n.func) == "TriggerDetector"
                  for k in n.keywords if k.arg == "chunk_size")
factor = re.search(r"-\((\d+) \* (\d+)\) // self\.chunk_size", ast.unparse(detector["update"]))
countdown = int(factor[1]) * int(factor[2]) // chunk_size
check("detection.md countdown", f"countdown of {countdown} calls" in detection, True)
check("detection.md restart", f"first {countdown - 1} calls" in detection, True)

# class signature, methods and errors
python_page = read("docs/python.md")
args = init.args.args[1:]
signature = ", ".join(
    f'{a.arg}={json.dumps(ast.literal_eval(d)) if ast.literal_eval(d) is not None else None}'
    for a, d in zip(args, init.args.defaults))
check("python.md signature", f"PreciseOnnxHotwordPlugin({signature})" in python_page, True)
public = {n for n in plugin if not n.startswith("_")}
check("python.md methods", sorted(r[0].split("(")[0] for r in rows("docs/python.md", "Method")),
      sorted(public))
sources = plugin_source + read("ovos_ww_plugin_precise_onnx/inference.py")
for message in ("Model not found", "Invalid onnx model input_shape"):
    check(f"python.md error {message}", message in python_page and message in sources, True)

# README example against the test that asserts the detection
example = re.search(r"```python\n(.*?)```", read("README.md"), re.S)[1]
ast.parse(example)
test = read("test/test_e2e_listener.py")
config = re.search(r"config=(\{.*?\})", example)[1]
check("README example config is the config of the test",
      ast.literal_eval(config), ast.literal_eval(re.search(r"config=(\{.*?\})", test)[1]))
wav = re.search(r'wave\.open\("([^"]+)"', example)[1]
check("README example audio file", ((ROOT / wav).is_file(), Path(wav).name in test), (True, True))
printed = re.search(r'print\("([^"]+)"\)', example)[1]
check("README example output", re.search(r"```text\n(.*?)\n```", read("README.md"), re.S)[1], printed)

# navigation
pages = sorted(p.name for p in (ROOT / "docs").glob("*.md") if p.name != "index.md")
check("README page table",
      sorted(m[1] for r in rows("README.md", "Page") if (m := re.search(r"\]\(docs/([^)]+)\)", r[0]))), pages)
check("index.md page table",
      sorted(re.search(r"\]\(([^)]+)\)", r[0])[1] for r in rows("docs/index.md", "Page")), pages)

print(f"compared: {COUNT[0]}, differences: {len(FAILURES)}")
sys.exit(1 if FAILURES else 0)
