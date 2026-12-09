# Review checklist (after `check_migration.py` passes)

`check_migration.py` proves the structure. These items need a reader. Answer each with
PASS, FAIL or n/a and the `file:line` that shows it; do not skip one silently.

1. **OneLogger is untouched.** `git diff -w` shows no removed, reordered or reworded
   OneLogger line. Indentation is the only change to those lines.
2. **Lens is optional.** No file but the shim imports `nemo.lens` or `opentelemetry`, and
   the packaging lists `nemo-lens` only as an optional extra, never as a hard dependency.
3. **Off by default.** With no environment variable set, a run exports nothing.
4. **Every rank sets up.** `setup()` is not under OneLogger's `enable_for_current_rank`
   guard or any other rank check, and it runs after `init_process_group`.
5. **Shutdown on every exit path.** `shutdown()` is in a `finally` that early returns and
   `sys.exit` paths pass through. A SIGTERM handler installed after `setup()` calls it or
   chains to the previous handler.
6. **The loop pass is a root.** `startup_span` closes before the loop, and nothing else
   is open around `loop_pass_span`.
7. **One iteration is one optimizer step**, data fetch included. With gradient
   accumulation, every micro-batch is inside one iteration span.
8. **One global step.** `loop_pass_span`, `iteration_span`, `checkpoint_save_span`,
   `checkpoint_finalize` and `evaluate_span` get the same monotonic global step for the
   same step, and it stays correct after a resume.
9. **Finalize runs every pass.** `checkpoint_finalize` is not inside the `if` that
   decides whether to save. `note_checkpoint_durable` is next to every
   `on_save_checkpoint_success`.
10. **Required attributes are true.** Every path that skips or drops the optimizer update
    without raising calls `mark_iteration_skipped` or `mark_update_failed`.
11. **Nothing is built for telemetry.** No helper argument is an f-string, a new dict, an
    `.item()` or a `cuda.synchronize()`. No training work sits under
    `if telemetry.is_enabled(...)`.
12. **Gaps are reported, not named.** No span exists for `optimizer_init`,
    `data_loading` or the whole run unless the user asked for a private
    `nv.<namespace>.*` span, and then it is in the `DETAIL` group.
13. **Minimal diff.** No unrelated formatting, renames or refactors. Code moves only
    where a new `with` indents it.
14. **No timer was dropped silently.** Every timer `find_onelogger_calls.py` lists under
    `UNMAPPED TIMERS` is in the report, either as a private span the user agreed to or
    under "Not migrated". No private span has a name starting with `nv.dl.`.
