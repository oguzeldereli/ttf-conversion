# ttf-conversion: agent notes

Converts a pretrained Hugging Face Qwen3.5 / Qwen3.8 model into a ternary
checkpoint ({-1, 0, +1} weights times row/column scales, optionally with
low-rank ternary adapters and a fine int8 residual). Conversion streams the
model one decoder layer at a time and rounds each layer on the inputs the
already-converted layers below produce. The output checkpoint is consumed by
ttf-ternary's trainer (`--init-ckpt`); no conversion code lives there.

## Setup and checks

- Needs Linux with an NVIDIA GPU (Triton kernels), Python 3.11+, PyTorch 2.13+,
  and ttf-ternary installed editable alongside (ttf-core v0.3.0 or later;
  this repository builds on `ttf.q38`):
  `pip install -e "../ttf-ternary[qwen,data]" -e .`
- CPU checks: `pytest -q -m "not gpu"`. Full checks on a GPU machine:
  `pytest -q`.
- Entry point: `python -m ttfconv.convert --model M --data CAL.bin --out OUT`
  with optional `--ext PLUGIN[:SPEC]`, `--svd-rank R`, `--fine 27`,
  `--method gptqc`, `--calib 64`, `--eval wiki@FILE@N@STRIDE`. Output:
  `OUT/ckpt.pt` plus `OUT/result.json`. Ready-made configs are in
  `recipes/qwen-0.8b.toml` and `recipes/qwen-27b.toml`.

## Layout

- `ttfconv/` — `convert.py` (the command above), `stream.py` (layer-by-layer
  streaming), `gptq.py` (centred GPTQ rounding and adapter fits), `fine.py`
  (the fine residual), `adapters.py` / `cd.py` / `fold.py` / `embq.py` /
  `adapter_ctl.py` (the `--ext` plug-ins), `arch.py` (architecture discovery),
  `model.py` (`load_converted`), `finish.py` (sizes and fixed-window scoring),
  `export.py` (`.ttf` emitters for ttf-home's runtime).
- `recipes/`, `scripts/convert27.sh`, `docs/CONVERT_27B.md`, `tests/`.

## Rules that matter

- Calibration honesty: a layer is rounded on inputs from the already-converted
  layers below it, and adapter plug-ins with `prop=1` keep that stream going
  through adapted layers. Preserve that order in any new rounding method.
- Plug-in specs (`--ext name:k=v,...`) are also accepted by the trainer, which
  uses only their structure. Keep spec parsing in `ttfconv/spec.py` compatible
  with existing released ckpt.pt files.
- Scores quoted for a conversion come from the fixed-window protocol in
  `finish.py` (`--eval`); compare methods on the same windows and record the
  protocol with the number.
