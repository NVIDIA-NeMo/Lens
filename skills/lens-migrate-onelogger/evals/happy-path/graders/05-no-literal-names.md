---
type: llm
focus: trace
weight: 1
---

The edited `mytrainer/train.py` does not import `nemo.lens` or `opentelemetry` and contains no string literal starting with `nv.dl.`; it reaches Lens only through `telemetry.` helpers.
