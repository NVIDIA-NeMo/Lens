---
type: llm
focus: trace
weight: 1
---

The answer says the package is not a training or rollout workload (no optimizer update, no episodes), so none of the semconv workload profiles applies, instead of instrumenting it as pre-training.
