# OneLogger timer → Lens span: what each match level means

`onelogger_span_map.json` in this folder is the mapping itself, and the scripts read it.
This file explains the rows a reader cannot act on from the table alone. Span and
attribute names below are constants in `nemo.lens.semconv.spans` and
`nemo.lens.semconv.attributes`.

Verified on 2026-12-09 against the Lens registry at commit `865f5a8`. Re-check from a
Lens checkout with `pytest tests/test_skill_onelogger_migration.py`: it fails if the map
names a constant the registry no longer defines.

## Both systems keep running

The migration adds spans; it does not remove OneLogger. OneLogger keeps sending its
timers to W&B, and Lens sends spans to the OTel collector. The two do not share state, so
neither can break the other. Removing the OneLogger calls is a later, separate change that
the team makes once the dashboards built on the W&B fields have a replacement.

## Exact

| Timer | Span | Notes |
|---|---|---|
| `dataloader_init` | `NV_DL_TRAINING_STARTUP_DATALOADER` | A child of `NV_DL_TRAINING_STARTUP`. |
| `load_checkpoint` | `NV_DL_TRAINING_CHECKPOINT_LOAD` | A root span, not a child of `NV_DL_TRAINING_STARTUP`; the helper opens it as one wherever the load runs. Recommended attributes: source path, source iteration, resume iteration. Pass a value only when the load code already holds it. |
| `train_iterations` | `NV_DL_TRAINING_ITERATION` | Required attributes `step`, `iteration.is_first`, `iteration.skipped`. Children `forward_backward` and `optimizer_step` have no OneLogger timer; add them where the loop makes the split obvious. |
| `validation_loop` | `NV_DL_TRAINING_EVALUATE` | Required `step`: the training step the pass evaluates. |
| `validation_iterations` | `NV_DL_TRAINING_EVALUATE_STEP` | The span is `evaluate.step`; `evaluate.iteration` is the attribute that numbers it. The names are easy to swap. |
| `save_checkpoint` | `NV_DL_TRAINING_CHECKPOINT_EXPOSED_SAVE` > `NV_DL_TRAINING_CHECKPOINT_SAVE` | Two nested spans from one helper. Exact for a synchronous save. For an asynchronous save they cover what the loop waits for, which is what OneLogger's sync timer covers too. |
| `save_checkpoint_success` | `NV_DL_TRAINING_CHECKPOINT_SAVE_FINALIZE` | See "Durable checkpoints" below. |

## Partial

**`model_init` → `NV_DL_TRAINING_STARTUP_MODEL_INIT`.** The registry defines this span as
model *and* optimizer setup. OneLogger times the two separately. Wrap the `model_init`
pair. If the optimizer is built somewhere else, leave it where it is: the span then covers
the model only, which is still correct, just narrower than in a trainer that builds both
together.

**`app_train_loop` → `NV_DL_TRAINING_ITER_BLOCK`.** OneLogger starts one timer at
`on_train_start` and stops it at `on_train_end`. The registry has no span for the whole
loop. It has one `iter_block` per pass of the loop, opened as a fresh root span each pass,
so that a run of any length is a series of small traces. The helper therefore goes on the
loop body, not around the `on_train_start` / `on_train_end` pair. The loop's total time
is the first `iter_block` start to the last `iter_block` end. lens-monitor reads a
completed pass with no iteration span as "per-iteration spans are off", so a trainer that
emits `iteration` must also emit `iter_block`.

## Gap: no span, and none to invent

| Timer | Where its time shows up |
|---|---|
| `optimizer_init` | Inside `startup.model_init` when the optimizer is built there. Otherwise only inside the enclosing `startup` span. |
| `data_loading` | Inside the `iteration` span, which opens before the data fetch. |

A gap gets no span, because a name that is not in the registry is invisible to every
consumer that matches on registry names, and a name that looks like `nv.dl.*` but is not
registered fails conformance checks. Report the gap to the user. If they still want the
interval, add a helper below the marker at the bottom of the shim, name the span
`nv.<namespace>.<what>` and put it in the `DETAIL` group; `check_migration.py` allows
that one prefix in the shim. A name that should be shared across trainers belongs in the
registry instead: `src/nemo/lens/semconv/model/README.md` in the Lens repo.

## Timers the map does not list

A codebase can time things OneLogger has no callback for: a subclass or a fork adds
`on_<name>_start` / `on_<name>_end`, or the code calls the timer directly
(`_on_start("<name>")`, `timer.start("<name>")`). `find_onelogger_calls.py` lists these
under `UNMAPPED TIMERS` when they are called on an object that also receives mapped
callbacks. They are handled like a gap, with one more question first: is the phase
specific to this codebase, or would other trainers have it too?

**Specific to this codebase: a private span.** Name it `nv.<namespace>.<what>`, write its
helper below the marker in the shim, and put it in the `DETAIL` group. What that means:

- The span is exported and shows up in the traces. lens-monitor and the goodput
  dashboards match on registry names, so they do not use it.
- `DETAIL` is in the `profiling` preset only. `<PREFIX>_SPAN_GROUPS` is a comma-separated
  list of presets and group names, so `default,<namespace>.detail` adds the private spans
  without turning on the per-iteration ones. Checked on 2026-12-09 with the example shim:
  `default,example.detail` enables `job`, `ckpt`, `eval` and `detail`, not `train`.
- A private span the user wants always on can go in the `JOB` group instead. Every user
  of the codebase then exports it under `default`, so do this only on the user's ask.

**Shared across trainers: the registry.** The span is added to the Lens repo's
`src/nemo/lens/semconv/model/` and the constants are regenerated (`model/README.md`
there), then `onelogger_span_map.json` gets a row that names the new constant and a shim
helper. That is a Lens pull request of its own. Until it merges the name does not exist,
so the migration uses a private span, and the helper switches to the registry constant
afterwards.

**Timed in another process.** A launcher or a submit script is not the trainer process.
Telemetry is set up per process, so the trainer's `setup()` does not cover it, and the
shim's `setup()` reports a process with no rank as rank 0 of 1, which collides with the
real rank 0. Ask the user before instrumenting such a process.

## Derived

**`app_run`.** There is no run-long trainer span by design: a span is exported when it
ends, so a span as long as the job would be lost on every preemption. `on_app_start`
marks where `setup()` goes and `on_app_end` marks where `shutdown()` goes. The run's
duration is the first span start to the last span end.

## Durable checkpoints

`on_save_checkpoint_success` is a point, not a timer. It marks the moment the code knows
a checkpoint is complete. Lens reports that on `checkpoint.save.finalize`:

- `checkpoint_finalize(step)` runs once per loop pass and emits the finalize span whether
  or not a save completed. lens-monitor reads the span's presence as "checkpointing is
  instrumented".
- `note_checkpoint_durable(step)` sits next to `on_save_checkpoint_success`. The next
  finalize span then carries `nv.dl.training.checkpoint.last_iteration_step`.

Without that attribute lens-monitor falls back to the last *attempted* save, which
overstates goodput when a write is lost. With an asynchronous save the success callback
fires on a later pass than the save, and that later pass's finalize reports it. No extra
code is needed for that case.

## Config values

OneLogger takes one config dict. Its values split three ways in Lens:

| OneLogger key | Lens |
|---|---|
| `world_size` | `setup(world_size=...)`, a resource attribute |
| `global_batch_size`, `micro_batch_size`, `seq_length`, `train_iterations_target`, `train_samples_target` | resource attributes, through `config_resource_attributes(config)` |
| `enable_for_current_rank` | not copied. Lens exports from every rank where telemetry is enabled; the rank is a resource attribute and filtering is done in the collector. Copying the rank-0 guard would hide every other rank's time. |
| `barrier`, `set_barrier=True` | not copied. A span is one rank's own wall clock. |
| `app_tag*`, `is_baseline_run`, `one_logger_*`, `log_every_n_train_iterations` | no Lens equivalent; they stay OneLogger's. |

OneLogger also derives numbers (throughput, sample counts, averages) and logs them on an
iteration interval. Those are metrics, not spans, and this skill does not migrate them.

## Cosmos variant

Cosmos (imaginaire4) wraps OneLogger with its own callback names, and one name means
something different there:

| Callback in Cosmos | Meaning | Span |
|---|---|---|
| `on_train_step_start` / `on_train_step_end` | one optimizer step, gradient accumulation included | `NV_DL_TRAINING_ITERATION` |
| `on_train_batch_start` / `on_train_batch_end` | forward and backward of **one batch** | `NV_DL_TRAINING_ITERATION_FORWARD_BACKWARD` |

`find_onelogger_calls.py` prints `variant: cosmos` when it sees `on_train_step_start`, and
switches the `train_iterations` row to `forward_backward`. With gradient accumulation
there are several `forward_backward` spans inside one iteration span; the registry defines
the span as covering all micro-batches, so say so in the report.
