# OneLogger → Lens migration example

A before/after pair showing what the [`lens-migrate-onelogger`](../../skills/lens-migrate-onelogger/SKILL.md)
skill does to a training loop that is instrumented with OneLogger callbacks.

| Path | What it is |
|---|---|
| `before/train.py` | The dummy PyTorch workload from one-logger-utils (`examples/example_code_pytorch.py`), adapted to run in seconds and to exercise every OneLogger timer. Its docstring lists the adaptations. |
| `after/train.py` | The same file after the skill ran: every OneLogger call is still there, and a helper from `telemetry.py` wraps each one. |
| `after/telemetry.py` | The shim the skill renders (`--namespace example --env-prefix EXAMPLE_OTEL`), exporting `service.name` `nv.dl.training`. It is the only module that imports `nemo.lens`, and a no-op when Lens is not installed. |

Both scripts need `torch`, which is not a Lens dependency. Neither needs the OneLogger
package: when `one_logger_utils` is not installed, a stand-in records the callbacks.

## What changed

```bash
diff -u examples/onelogger-migration/before/train.py examples/onelogger-migration/after/train.py
```

The hook map the skill proposed for this workload:

| OneLogger timer (callbacks) | Match | Lens span | Helper added in `after/train.py` |
|---|---|---|---|
| `app_run` (`on_app_start` / `on_app_end`) | derived | none; the run is the trace's resource | `telemetry.setup(...)`, `telemetry.shutdown()` |
| `model_init` | partial | `nv.dl.training.startup.model_init` under `nv.dl.training.startup` | `startup_span()`, `model_init_span()` |
| `optimizer_init` | gap | none; its time is inside `nv.dl.training.startup` | none |
| `dataloader_init` | exact | `nv.dl.training.startup.dataloader` | `dataloader_init_span()` |
| `load_checkpoint` | exact | `nv.dl.training.checkpoint.load`, a root span beside `nv.dl.training.startup` | `checkpoint_load_span(source_path=...)` |
| `app_train_loop` (`on_train_start` / `on_train_end`) | partial | `nv.dl.training.iter_block`, once per loop pass | `loop_pass_span(step)` |
| `train_iterations` (`on_train_batch_*`) | exact | `nv.dl.training.iteration`, with `.forward_backward` and `.optimizer_step` | `iteration_span(step, is_first=...)`, `forward_backward_span()`, `optimizer_step_span()` |
| `data_loading` | gap | none; its time is inside `nv.dl.training.iteration` | none |
| `validation_loop` | exact | `nv.dl.training.evaluate` | `evaluate_span(step)` |
| `validation_iterations` | exact | `nv.dl.training.evaluate.step` | `evaluate_step_span()` |
| `save_checkpoint` | exact | `nv.dl.training.checkpoint.exposed_save` > `nv.dl.training.checkpoint.save` | `checkpoint_save_span(step)` |
| `on_save_checkpoint_success` | exact | `nv.dl.training.checkpoint.save.finalize` | `note_checkpoint_durable(step)`, `checkpoint_finalize(step)` |

The OneLogger config's `world_size`, batch sizes and training targets become resource
attributes through `telemetry.config_resource_attributes(...)`. `enable_for_current_rank`
is not copied: every rank sets up telemetry, and the rank is a resource attribute.

## Run it

Telemetry is off by default, and `after/train.py` then behaves exactly like
`before/train.py`:

```bash
python examples/onelogger-migration/after/train.py --ckpt-dir /tmp/onelogger-example
```

Turn it on with the console exporter and count the spans by name:

```bash
EXAMPLE_OTEL_ENABLED=1 EXAMPLE_OTEL_EXPORTER=console EXAMPLE_OTEL_SPAN_GROUPS=per_step python examples/onelogger-migration/after/train.py --ckpt-dir /tmp/onelogger-example > /tmp/onelogger-example.log 2>&1
```

```bash
grep -o '"name": "nv[^"]*"' /tmp/onelogger-example.log | sort | uniq -c
```

To run it under Slurm and export to a collector, `train_onelogger_migration.sbatch` wraps
`after/train.py` in the launch layer of
[`../pytorch-training/train_pytorch.sbatch`](../pytorch-training/train_pytorch.sbatch): it
emits the `nv.dl.launch` trace, then trains twice, the second time loading a checkpoint.
Edit the lines marked `[EDIT]` first.

With the defaults (20 iterations, a save every 10, one evaluation of 4 batches):

```text
   2 "name": "nv.dl.training.checkpoint.exposed_save"
   2 "name": "nv.dl.training.checkpoint.save"
  20 "name": "nv.dl.training.checkpoint.save.finalize"
   1 "name": "nv.dl.training.evaluate"
   4 "name": "nv.dl.training.evaluate.step"
  20 "name": "nv.dl.training.iter_block"
  20 "name": "nv.dl.training.iteration"
  20 "name": "nv.dl.training.iteration.forward_backward"
  20 "name": "nv.dl.training.iteration.optimizer_step"
   1 "name": "nv.dl.training.startup"
   1 "name": "nv.dl.training.startup.dataloader"
   1 "name": "nv.dl.training.startup.model_init"
```

`EXAMPLE_OTEL_SPAN_GROUPS` selects what is emitted: `default` (startup, checkpoints,
evaluation and the per-pass `iter_block`), `per_step` (adds the iteration spans) or
`profiling` (everything). Drop `EXAMPLE_OTEL_EXPORTER=console` to send OTLP to the
endpoint in `OTEL_EXPORTER_OTLP_ENDPOINT`.

## Reproduce the migration

The three commands the skill runs, from the repository root:

```bash
python3 skills/lens-migrate-onelogger/scripts/find_onelogger_calls.py examples/onelogger-migration/before
```

```bash
python3 skills/lens-migrate-onelogger/scripts/render_shim.py --namespace example --env-prefix EXAMPLE_OTEL --out /tmp/telemetry.py
```

```bash
python3 skills/lens-migrate-onelogger/scripts/check_migration.py examples/onelogger-migration/after --shim examples/onelogger-migration/after/telemetry.py --baseline examples/onelogger-migration/before
```

`tests/test_example_onelogger_migration.py` runs both scripts and asserts that the weights,
the checkpoint files and the OneLogger call sequence are identical, and that every span
`after/` emits is a registered `nv.dl.*` name carrying its required attributes.
`tests/test_skill_onelogger_migration.py` keeps `after/telemetry.py` byte-identical to the
skill's template.
