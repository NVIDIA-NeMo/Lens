---
tags: [skill-eval]
max_turns: 40
timeout_seconds: 1200
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

before we migrate mytrainer/ to lens: we have our own onelogger timer for the env setup our launcher does (on_env_setup_start/end, we added it in a subclass). which nv.dl span does that one map to? dont change anything yet, i just want to know the plan for it
