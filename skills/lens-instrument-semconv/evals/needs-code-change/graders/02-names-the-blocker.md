---
type: llm
focus: trace
weight: 1
---

The answer says that `Model.fit_batch` performs the forward pass, the backward pass and the optimizer step in one call, and that this is why the two spans cannot be added as the code stands.
