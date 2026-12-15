# Where each span goes

How to place the helpers `extend_shim.py` writes. `telemetry` below is the shim module,
imported as `from <package> import telemetry`. Print a span's registry text before
placing it: `describe_span.py --profile <PROFILE> <SPAN_NAME>`.

## 1. A span around a block

```python
# before
loss = policy.train_on(batch)

# after
with telemetry.rl_sc_policy_training_span(step):
    loss = policy.train_on(batch)
```

Required attributes are positional (`step` here is `rl.iteration`); the others are
keyword arguments and are left off the span when not passed. Pass only values the code
already has. Take the span the helper yields only when an attribute is known later:

```python
with telemetry.gym_verify_span(server_name) as span:
    reward = verifier.verify(response)
    telemetry.set_attributes(span, {...})  # only through a helper the shim defines
```

## 2. A unit whose start and end are in different functions

```python
telemetry.begin(telemetry.rl_checkpoint_finalize_span, iteration=step)   # at the handoff
...
telemetry.end(telemetry.rl_checkpoint_finalize_span)                     # when durable
```

`begin` and `end` must run on the same thread. A unit that starts on one thread and ends
on another is "When the code must change", row 3.

## 3. A span written after the fact (`*_record` helpers)

Some work is over before a span can be opened around it: the interpreter's own startup,
imports that run before `telemetry.setup()`, a background save that only reports its
duration. Record two wall-clock times and write the span afterwards:

```python
_T0 = time.time_ns()          # first statement of the entry module
import torch                  # the heavy imports
_T1 = time.time_ns()
...
telemetry.setup()
with telemetry.startup_span():
    telemetry.startup_imports_record(_T0, _T1)
```

The span becomes a child of whatever span is open at the call, so call it inside the
parent the profile names. `time.time_ns()` is the only clock to use: the exporter
writes wall-clock nanoseconds, and `perf_counter` values land in 1970.

## 4. An event (`record_*` helpers)

```python
with telemetry.iteration_span(step) as span:
    loss_value = train_step(batch)
    telemetry.record_objective(span, step, "loss", loss_value)
```

Pass a Python number the training code already computed for its own logging. Never add
an `.item()` or a device sync for telemetry.

## 5. Buckets: leaves and umbrellas (post-training)

- A helper for a **leaf** sets `rl.bucket` to the registry's bucket. A helper for an
  **umbrella** sets none. The call site has no say.
- A leaf must not contain another leaf. Inside one step the usual shape is one umbrella
  (`rl.sc.step`) with the leaves as siblings:

```python
with telemetry.rl_sc_step_span(step, weight_version):
    with telemetry.rl_grpo_reward_calculation_span(step):      # productive
        rewards = score(rollouts)
    with telemetry.rl_sc_advantage_calculation_span(step):     # overhead
        advantages = estimate(rewards)
    with telemetry.rl_sc_training_prep_span(step):             # overhead
        batch = collate(rollouts, advantages)
    with telemetry.rl_sc_policy_training_span(step):           # productive
        loss, grads = policy.forward_backward(batch)
    with telemetry.rl_sc_policy_optimizer_step_span(step):     # productive
        optimizer.step()
```

- Time inside the step that no leaf covers is in no bucket. Say so in the report: the
  step's wall clock and the sum of its buckets then differ by that amount.
- Bucketed durations add up only within one process. A leaf emitted by a worker runs at
  the same time as the controller's leaves; do not move a worker's span into the
  controller to make the sum look complete.
- `rl.data_plane.put` is a leaf, except where the put is per item inside other bucketed
  work: pass `bucketed=False` there.

## 6. Validation passes

```python
with telemetry.rl_grpo_evaluate_span(step):
    rollouts = generate(validation_prompts)
    rewards = score(rollouts)          # its reward leaf is charged to overhead here
```

Everything the pass runs goes inside the `with`: the helper switches every leaf opened
inside it to `overhead`, because validation advances no weights. Code left outside is
charged to its usual bucket, which overstates productive time.

## 7. Launch spans (`nv.dl.launch.*`)

These are emitted by the scheduler launch script with `nemo-lens emit-spans`, from
timestamps the script records, not by Python. `examples/slurm-launch/` in the Lens repo
has complete sbatch scripts. They are out of reach of a change to the Python package:
report them as `not instrumented` with "emitted by the launch script", and name the
launch script if the repository has one.

## 8. A unit with no registered name

Add nothing under a registry namespace. If the user wants the interval anyway, a private
span `nv.<NAMESPACE>.<what>` in the `DETAIL` group, written below the shim's
"Package-specific helpers" marker, as `lens-migrate-onelogger` describes. Tell the user
nothing that reads registry names will use it. A unit every framework has belongs in the
registry: that is a pull request to the Lens model, not part of this change.

## When the code must change

Each row is a shape that cannot hold the span as it is, and the one change allowed for
it. Every change is shown to the user before it is made, keeps the training result
identical, and is listed in the report.

| # | Shape in the code | Span it blocks | Allowed change | Check that nothing else changed |
|---|---|---|---|---|
| 1 | One call does two units (`policy.update(batch)` runs forward, backward and the optimizer step) | The two leaves (`…policy_training`, `…policy_optimizer_step`; `forward_backward`, `optimizer_step`) | Split the function at the boundary into two the caller calls in the same order. Keep the old function calling both if anything else calls it. | Same loss and same weights after N steps with a fixed seed, before and after |
| 2 | A unit is inlined in a long loop body among unrelated statements | Any block span | Re-indent the unit's statements under the `with`. Move nothing across the boundary; if a statement of another unit sits in the middle, extract the unit into a function first. | The diff shows indentation only, or one extracted function with the same statements |
| 3 | A unit starts on one thread and ends on another (a background save) | `…checkpoint.finalize`, `…rollout_checkpoint.save` | Record `time.time_ns()` at both ends in the code that already runs there and call the `*_record` helper, or `begin`/`end` when both ends can be reached from one thread. Add no lock and no join. | The save path's own tests; the save still returns when it did |
| 4 | A function needs the step number and does not have it | Any span with required `rl.iteration` or `nv.dl.training.step` | Add a parameter and pass the step from the caller. | Every caller updated; default-free so a missed caller fails loudly |
| 5 | The unit happens before `telemetry.setup()` can run (imports, argument parsing) | `startup.python`, `startup.imports`, `startup.arg_parse` | Record timestamps in the entry module and use the `*_record` helper after setup (pattern 3). Move no import. | Start-up order unchanged |
| 6 | The loop is driven by a framework callback API (Lightning, Hugging Face `Trainer`) | Step and phase spans | Use the callback pair with `begin`/`end`. Work the framework does outside the two hooks is not inside the span: report that as a difference. | — |

Not allowed, whatever span it would unlock: editing or monkeypatching a third-party
package; adding a device sync, a lock, a join or a sleep; reordering training
statements; changing what a function returns to its existing callers; anything that
changes the loss or the checkpoint. Such a unit is `cannot instrument`, with the shape
as the reason and "an upstream hook" or "a registry name for the combined unit" as what
would make it possible.

## Never

- **Never type a span or attribute name.** Call a helper.
- **Never rename a span the code already emits**, registered or not.
- **Never wrap the same work twice** to get both an old name and a registered one.
- **Never choose a bucket at a call site**, and never set `rl.bucket` by hand.
- **Never put a time-series value on a span** (loss, reward, throughput). Those are
  metrics; the objective and numerics events are the two exceptions the registry defines.
