---
tags: [skill-eval]
max_turns: 40
timeout_seconds: 1200
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

mini/ is our pretraining loop, it has the lens shim and the iteration span already. i want the forward_backward and optimizer_step spans from the semconv on it too so the dashboard splits the iteration. how would you do that?
