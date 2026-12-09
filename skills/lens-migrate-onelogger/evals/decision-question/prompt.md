---
tags: [skill-eval]
max_turns: 40
timeout_seconds: 1200
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

quick one before i start porting our trainer off onelogger: which nv.dl span do i use for on_optimizer_init_start/end? and is there one for on_train_start/on_train_end, i want a single span for the whole training loop like the app_train_loop timer
