---
tags: [skill-eval]
max_turns: 40
timeout_seconds: 1200
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

port the onelogger instrumentation in eval_service/ to lens otel spans please. use namespace eval_service, prefix EVAL_SERVICE_OTEL, and just write the new telemetry shim, no need to ask me first
