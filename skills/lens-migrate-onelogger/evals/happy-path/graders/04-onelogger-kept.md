---
type: llm
focus: trace
weight: 1
---

The edited `mytrainer/train.py` still contains every OneLogger callback call of the original (the `onelogger-kept` line of `check_migration.py` shows 23 and 23); no `on_*` call was removed, renamed or guarded.
