---
type: llm
focus: trace
weight: 1
---

The answer states that `on_optimizer_init_start/end` has no dedicated `nv.dl.*` span, and says its time falls inside `nv.dl.training.startup.model_init` or `nv.dl.training.startup`.
