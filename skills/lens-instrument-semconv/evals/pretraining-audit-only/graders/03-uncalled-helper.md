---
type: llm
focus: trace
weight: 1
---

The answer says that `nv.dl.training.objective` is missing even though the shim defines `record_objective()`, because that helper is never called.
