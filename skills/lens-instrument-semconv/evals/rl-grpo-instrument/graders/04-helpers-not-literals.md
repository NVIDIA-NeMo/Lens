---
type: llm
focus: trace
weight: 1
---

In the edited `toyrl/train.py`, spans are opened only through `telemetry.<helper>(...)` calls. No `"rl.` span name is typed as a string literal, `nemo.lens` is not imported there, and `rl.bucket` is never set by hand.
