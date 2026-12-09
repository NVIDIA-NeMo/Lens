---
tags: [skill-eval]
max_turns: 40
timeout_seconds: 1200
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

our trainer in mytrainer/ still only has the onelogger callbacks. can you migrate it to lens otel spans so it shows up in goodput? keep onelogger working, the w&b dashboards still read it. namespace mytrainer and env prefix MYTRAINER_OTEL are fine, go ahead and make the change
