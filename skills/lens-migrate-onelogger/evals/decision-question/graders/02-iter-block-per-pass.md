---
type: llm
focus: trace
weight: 1
---

The answer states that there is no single span covering the whole training loop, and that `nv.dl.training.iter_block` is emitted once per loop pass (per iteration of the loop), not once per run.
