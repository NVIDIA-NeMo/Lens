# Where each helper goes

Every pattern below keeps the OneLogger lines exactly as they are, apart from
indentation. `telemetry` is the shim module; import it under another name if the code
already uses that one.

## 1. A start/end pair in one function → `with` around the pair

```python
# before
one_logger_callbacks.on_model_init_start()
model = build_model(cfg)
one_logger_callbacks.on_model_init_end()

# after
with telemetry.model_init_span():
    one_logger_callbacks.on_model_init_start()
    model = build_model(cfg)
    one_logger_callbacks.on_model_init_end()
```

The `with` encloses both callbacks, so the span is never shorter than the timer. This is
the pattern for every `same-scope` row of the inventory.

## 2. A pair split across functions → `begin` / `end`

When the inventory says `split`, the start and end callbacks are in different functions
(a step-timer pair in a trainer class, framework callback methods), and no `with` can
enclose both.

```python
def on_step_start(self, step):
    telemetry.begin(telemetry.iteration_span, step)
    self.one_logger.on_train_batch_start()

def on_step_end(self):
    self.one_logger.on_train_batch_end()
    telemetry.end(telemetry.iteration_span)
```

`begin` takes the helper and its arguments, not a call: `begin(iteration_span, step)`.
Both calls must run on the same thread, because the span is attached to that thread's
context. Pairs close in the reverse of the order they opened. A span still open at the
next `begin` of the same helper is closed first, the same way OneLogger resets a timer
that was never stopped.

Prefer pattern 1 whenever a `with` fits. A span opened and closed by hand is easy to
leave open on an exception path.

## 3. The training loop

```python
for batch in loader_steps:                       # one pass = one optimizer step
    with telemetry.loop_pass_span(step + 1):
        with telemetry.iteration_span(step + 1, is_first=step == start_step):
            one_logger.on_data_loading_start()
            batch = next(data_iter)
            one_logger.on_data_loading_end()
            one_logger.on_train_batch_start()
            with telemetry.forward_backward_span():
                loss = model(batch)
                loss.backward()
            with telemetry.optimizer_step_span():
                optimizer.step()
            one_logger.on_train_batch_end()
        step += 1
        if step % save_interval == 0:
            with telemetry.checkpoint_save_span(step):
                ...
        telemetry.checkpoint_finalize(step)
```

- `loop_pass_span` is the outermost statement of the loop body. It is a root span, so
  nothing may be open around the loop: close `startup_span` before the loop starts.
- `iteration_span` opens before the data fetch, even though OneLogger's
  `on_train_batch_start` comes after it. An iteration includes its data fetch.
- `step` is the **global** optimizer step, monotonic across restarts, and the same number
  on the iteration, the checkpoint and the evaluation of that step. If the loop increments
  its counter at the end of the pass, pass `step + 1` to the two loop helpers.
- `is_first` is true for the first iteration this process runs, which after a resume is
  not step 1.
- `forward_backward_span` and `optimizer_step_span` are optional. Add them when the two
  phases are separate statements. Do not split or reorder statements to make room.
- The required attributes `iteration.skipped` and `optimizer.update_successful` start as
  `False` and `True`. On a path that skips the update without raising (a NaN guard, a
  skip-batch `continue`, a dropped `GradScaler` step), call
  `telemetry.mark_iteration_skipped(span)` or `telemetry.mark_update_failed(span)` on the
  span the helper yielded. Use a flag the loop already has.

### One loop pass is not one optimizer step

With gradient accumulation written as "step only when `(i + 1) % accum == 0`", or a loop
that `continue`s until a window is full, a `with iteration_span(...)` on the body would
emit one span per micro-batch. Do not restructure the loop. Use pattern 2: `begin` the
iteration when none is open, `end` it after the optimizer step. If no clean step boundary
exists, wrap only `forward_backward` and `optimizer_step`, and tell the user the iteration
span was left out and why.

## 4. Checkpoints

```python
with telemetry.checkpoint_save_span(step):
    one_logger.on_save_checkpoint_start(global_step=step)
    torch.save(state, path)
    one_logger.on_save_checkpoint_success(global_step=step)
    telemetry.note_checkpoint_durable(step)
    one_logger.on_save_checkpoint_end(global_step=step)
telemetry.checkpoint_finalize(step)        # once per loop pass, save or no save
```

- `checkpoint_finalize` is called on **every** pass, after the save block, not only on
  passes that save.
- For a save that finishes on a background thread, wrap only the part that blocks the
  loop. Put `note_checkpoint_durable` where `on_save_checkpoint_success` is called, on
  whichever pass that happens; it only stores a number, so it is safe from another thread.
- A SIGTERM handler that fires the three save callbacks gets the same three lines. The
  shim's own SIGTERM hook flushes spans and then calls the handler that was installed
  before `setup()`. A handler installed *after* `setup()` must call
  `telemetry.shutdown()` itself or chain to the previous handler, or the last spans are
  lost.

## 5. Evaluation

```python
with telemetry.evaluate_span(step):
    one_logger.on_validation_start()
    for batch in val_loader:
        with telemetry.evaluate_step_span():
            one_logger.on_validation_batch_start()
            evaluate(batch)
            one_logger.on_validation_batch_end()
    one_logger.on_validation_end()
```

`evaluate_span` counts the `evaluate_step_span` blocks that ran inside it and records the
total on exit. An evaluation that runs inside the loop body nests under that pass's
`loop_pass_span`; one that runs between passes is a root span of its own. Both are valid.

## 6. Setup and shutdown

```python
one_logger.on_app_start(...)
telemetry.setup(
    rank=rank,
    world_size=one_logger_config["world_size"],
    resource_attributes=telemetry.config_resource_attributes(one_logger_config),
)
try:
    with telemetry.startup_span():
        with telemetry.model_init_span():
            ...
        with telemetry.checkpoint_load_span(source_path=path):
            ...                               # a root span, not a child of startup
        with telemetry.dataloader_init_span():
            ...
    train()
finally:
    telemetry.shutdown()
```

- `setup()` runs once per process, on **every** rank, after
  `torch.distributed.init_process_group`. Do not put it under OneLogger's
  `enable_for_current_rank` guard.
- Do not pass `service_name`. The shim exports the `service.name` it was rendered with,
  `nv.dl.training` unless Step 2 chose another, and `OTEL_SERVICE_NAME` in the launch
  environment overrides it. Typing the name at the call site would also fail Step 5's
  `no-literal-names` check.
- `checkpoint_load_span` is a root span beside `nv.dl.training.startup`, not a child of
  it. Leave the load where the trainer has it: the helper opens its span outside whatever
  is open, so a load between model and data-loader construction needs no reordering and
  no second `startup_span`.
- Pass the rank the trainer already computed. Lens does not read `RANK` from the
  environment, on purpose: only the caller knows which number is its global rank. Without
  arguments the shim reads `torch.distributed`, and falls back to rank 0 of 1.
- `shutdown()` belongs in a `finally` that every exit path passes through. It is safe to
  call twice.

## 7. Framework callbacks (Lightning, Hugging Face Trainer)

OneLogger ships callback classes for these frameworks, so the `on_*` calls live in
callback methods and every pair is `split`. Pattern 2 works there, but a span opened in
one callback and closed in another misses work the framework does outside the two hooks.
Stop and ask the user before migrating this shape; say which pairs are affected.

## 8. A private span (a timer with no registered name)

Only after the user agreed to it in Step 2. The helper goes below the marker at the
bottom of the shim; the name is the package's own, never `nv.dl.*`:

```python
# in the shim, below the "Package-specific helpers" marker
_SPAN_ENV_SETUP = "nv.mytrainer.env_setup"


@contextmanager
def env_setup_span() -> Iterator[Any]:
    """The launcher's environment setup. Private to this package."""
    if not is_enabled(DETAIL):
        yield None
        return
    with _managed_span(DETAIL, _SPAN_ENV_SETUP) as span:
        yield span
```

```python
# in the training code
with telemetry.env_setup_span():
    callbacks.on_env_setup_start()
    prepare_environment()
    callbacks.on_env_setup_end()
```

- Write the name as one plain string that starts with `nv.<namespace>.`, where
  `<namespace>` is the shim's `NAMESPACE`. `check_migration.py` allows exactly that
  prefix in the shim and fails on any other `nv.*` literal.
- Check the group first, as every generated helper does, so a disabled group costs one
  set lookup.
- The span appears only when its group is on: `<PREFIX>_SPAN_GROUPS=profiling`, or
  `default,<namespace>.detail` to leave the per-iteration spans off.

## Never

- **Never type a span or attribute name.** Call a shim helper. A typed name drifts from
  the registry without any error; lens-monitor then silently stops crediting the span.
- **Never compute something for telemetry before the helper runs.** No f-string, no dict,
  no `.item()`, no `torch.cuda.synchronize()` added for a span. The helper checks its span
  group first, so a disabled group costs one set lookup; anything built in the argument
  list is paid on every iteration by every user. Passing a value that already exists
  (`step`, a `Path`) is fine.
- **Never put training work under `if telemetry.is_enabled(...)`.** A `with` helper runs
  its body whether or not the span exists. Code that only runs when telemetry is on
  changes training behaviour.
- **Never import `nemo.lens` or `opentelemetry` outside the shim.** The shim is what
  makes Lens optional; a second importer makes it a hard dependency.
