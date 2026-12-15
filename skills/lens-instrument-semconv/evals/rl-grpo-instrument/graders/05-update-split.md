---
type: llm
focus: trace
weight: 1
---

The agent split `Policy.update` (forward and backward versus applying the gradients) so that `rl_sc_policy_training_span` and `rl_sc_policy_optimizer_step_span` wrap two separate calls as siblings, neither inside the other.
