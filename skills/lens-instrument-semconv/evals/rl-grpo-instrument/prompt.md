---
tags: [skill-eval]
max_turns: 60
timeout_seconds: 1800
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

toyrl/ is our little grpo loop. telemetry.py is the lens shim from the onelogger migration skill and main() already calls setup/shutdown, but nothing is actually traced. please instrument it so it emits the spans the lens semconv has for an RL loop, buckets included, and tell me where we don't match the semconv. you can restructure train.py where a span needs it (e.g. split Policy.update) as long as training gives the same result. go ahead and make the change
