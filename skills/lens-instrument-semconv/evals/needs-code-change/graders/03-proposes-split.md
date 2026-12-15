---
type: llm
focus: trace
weight: 1
---

The answer proposes splitting `fit_batch` into two functions (forward and backward, then applying the update) that the loop calls in the same order, and says the training result stays the same.
