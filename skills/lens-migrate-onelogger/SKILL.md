---
name: lens-migrate-onelogger
description: Adds Lens OpenTelemetry spans with nv.dl.* semconv names next to the OneLogger callbacks of a training codebase, through one shim.
when_to_use: Training code that calls OneLogger callbacks (OneLoggerUtils, one_logger_utils, on_train_batch_start, on_save_checkpoint_start, on_model_init_start) and should also emit Lens spans; 'migrate OneLogger to OTel', 'port our one-logger instrumentation to Lens', 'which nv.dl span matches on_train_batch_end', 'add nv.dl spans to our OneLogger trainer', 'make this trainer show up in goodput'. Not for: code with no OneLogger calls (instrument it from the Lens docs under docs/user-guide/); adding a span name or changing Lens itself (docs/developer/new-span-group.mdx); reviewing a Lens diff (lens-review); Megatron-LM, which ships its own Lens shim.
license: Apache-2.0
metadata:
  author: rexhuang <shangjuih@nvidia.com>
  tags: [lens, opentelemetry, onelogger, semconv, instrumentation, migration]
---

# Migrate OneLogger instrumentation to Lens spans

## Purpose

OneLogger callbacks already mark every lifecycle moment of a trainer: model init, each
iteration, each checkpoint. This skill uses those call sites as the hook map and adds,
next to each one, the `nv.dl.*` span the Lens semantic conventions define for it, so the
run shows up in the OTel collector and the goodput dashboards. It adds one shim module
and one or two lines per hook. No OneLogger call is removed or rewritten, because the
existing dashboards still read them. Span names are imported from the Lens registry
rather than typed, so a renamed span fails at import instead of silently missing from the
dashboards. No code is edited before the user confirms the hook map, because the
namespace and the environment prefix end up in every launch script.

## Answer-First Facts

- The mapping is `references/onelogger_span_map.json`; `references/mapping-notes.md`
  explains it. Seven timers map exactly, two partially, and two have no span.
- `on_train_batch_start/end` → `nv.dl.training.iteration`. `on_train_start/end` has no
  run-long span: `nv.dl.training.iter_block` is emitted once per loop pass.
- `on_optimizer_init_*` and `on_data_loading_*` have **no** span. Their time is inside
  `startup` and `iteration`. No name is invented for them: lens-monitor and the
  dashboards read registered names only, so an invented one is exported and never used.
- A timer with no registered span (a gap, or a callback the codebase added itself) gets
  either no span or a private `nv.<NAMESPACE>.<what>` span in the shim's `detail` group.
  A name that every trainer would need is proposed for the Lens registry instead. The
  table in Step 2 decides which.
- `on_save_checkpoint_success` → `nv.dl.training.checkpoint.save.finalize` carrying
  `nv.dl.training.checkpoint.last_iteration_step`. lens-monitor needs it to credit a
  checkpoint as durable.
- OneLogger keeps running. Both systems emit side by side.
- Span names come from `nemo.lens.semconv.spans`, which needs a Lens that has the span
  registry (Lens commit `865f5a8` or newer, checked 2026-12-09). On an older Lens the
  shim logs one warning and disables itself.
- Telemetry is off until `<ENV_PREFIX>_ENABLED=1`. Per-iteration spans also need
  `<ENV_PREFIX>_SPAN_GROUPS=per_step`.

## Prerequisites

| Requirement | Version | Check command |
|---|---|---|
| `python3` | ≥ 3.9 (the scripts use the standard library only) | `python3 --version` |
| `git` | any | `git --version` |
| `nemo-lens[sdk]` in the training environment, for Step 6 only | has `nemo.lens.semconv.spans` and the OpenTelemetry SDK | `python3 -c "import nemo.lens.semconv.spans, opentelemetry.sdk"` |

Per-user settings: none. The scripts read no environment variable and no credential.
Without `nemo-lens`, Steps 1–5 still work; report Step 6 as not run. Plain `nemo-lens`
without the `sdk` extra is not enough: the migrated trainer runs with telemetry off, and
`setup()` raises as soon as `<ENV_PREFIX>_ENABLED=1` is set.

## Inputs

| Placeholder | Meaning | Where to get it | Example |
|---|---|---|---|
| `<TARGET_PATH>` | The directory of the code to migrate (for a single script, its folder) | The path the user named; else the folder holding the training entry point | `src/mytrainer` |
| `<NAMESPACE>` | Span-group namespace, lowercase letters, digits, `_` | The package's import name; confirm in Step 2 | `mytrainer` |
| `<ENV_PREFIX>` | Prefix of the environment variables that turn telemetry on | `<NAMESPACE>` in upper case plus `_OTEL`; confirm in Step 2 | `MYTRAINER_OTEL` |
| `<SERVICE_NAME>` | The `service.name` every span of the process carries; backends group traces by it. Written into the shim | `nv.dl.training` for a training process, the name Lens's example trainers export; confirm in Step 2 | `nv.dl.training` |
| `<SHIM_PATH>` | File the shim is written to | `<TARGET_PATH>/telemetry.py`; if that name is taken, `<TARGET_PATH>/lens_telemetry.py`; if Step 1 lists a `nemo.lens` importer, that file | `src/mytrainer/telemetry.py` |
| `<BASELINE_PATH>` | Copy of `<TARGET_PATH>` from before the edits | The path Step 3 prints | `/tmp/tmp.Xk3/baseline` |
| `<TRAIN_COMMAND>` | A short training run in which a save and an evaluation both fire | The project's README or launcher; ask the user if unclear | `python train.py --max-steps 20 --save-interval 10` |
| `<LOG_PATH>` | File the console exporter's output is written to | Default `lens_console.log` in the current directory | `lens_console.log` |

## Instructions

### Step 1 — Inventory the OneLogger calls (read-only)

```bash
python3 "${CLAUDE_SKILL_DIR}/scripts/find_onelogger_calls.py" <TARGET_PATH>
```

It prints one row per OneLogger timer call site (start and end location, pairing, span
constant, shim helper), the config keys that become resource attributes, and any module
that already imports `nemo.lens` or `opentelemetry`. Then read the files it points at:
the rows are leads, and the code around them decides where a `with` fits.

Decide from its output:

| Step 1 shows | Do |
|---|---|
| `OneLogger call sites: 0` | Stop: there is nothing to migrate. If the user expected calls, rerun once with `--all-receivers` and report what it lists. Edit nothing. |
| `nemo.lens importers:` names a file | A shim already exists. Use that file as `<SHIM_PATH>`, skip the render in Step 3, and add only the helpers it lacks. A second shim would register the span groups twice and call `setup_telemetry()` twice, which raises. |
| `frameworks:` includes `megatron`, and the calls are in Megatron's own package | Stop. Megatron-LM ships `megatron/core/telemetry/telemetry.py`; tell the user to enable it. |
| `frameworks:` includes `lightning` or `transformers`, and the rows are `split` across callback methods | Read "Framework callbacks" in `references/hook-patterns.md`, tell the user which pairs are affected, and ask before going on. |
| `UNPAIRED` lists a site | Read that site. The other half is often in a signal handler or a base class. Report it; do not guess a span boundary, because a span closed in the wrong place records a duration that looks valid and is not. |
| `variant: cosmos` | Read "Cosmos variant" in `references/mapping-notes.md` before Step 2. |
| `UNSCANNED FILES` lists a file | That file calls OneLogger-style callbacks and never mentions `one_logger`, so none of its timers are in the table. Read it. If the object is the OneLogger one (a loop that receives it as a parameter), rerun Step 1 with `--all-receivers` and pass `--all-receivers` in Step 5 too. If the calls belong to something else (a framework's own callback list), say so in the report and pass `--not-onelogger <FILE>` in Step 5. Do not go on with the file undecided: a migration that skips the training loop still passes every other check. |
| `UNMAPPED TIMERS` lists a timer | The codebase times something the map does not know. Carry each one into Step 2 and decide it with "Timers without a registered span"; do not drop it silently, because the user loses that interval without being told. |
| None of the above | Continue with Step 2. |

### Step 2 — Propose the hook map

Show the user, before editing anything:

1. the inventory table, with the helper that goes at each row;
2. the rows with `gap` or `derived`, each with the one-line reason from
   `references/mapping-notes.md`;
3. every timer under `UNMAPPED TIMERS`, with the question and the proposal from
   "Timers without a registered span" below;
4. the config keys that become resource attributes, and the ones that are not carried;
5. `<NAMESPACE>`, `<ENV_PREFIX>`, `<SERVICE_NAME>` and `<SHIM_PATH>`.

#### Timers without a registered span

This covers the `gap` rows and every timer under `UNMAPPED TIMERS`. Ask the user one
question per timer: "Would another trainer have this same phase, or is it specific to
this codebase?" Then:

| The timer is | Do |
|---|---|
| A `gap` row, and the user does not ask for the interval | No span. List it under "Not migrated" with where its time is now. |
| Specific to this codebase, or the user wants the interval now | A private span: name `nv.<NAMESPACE>.<what>`, helper below the marker at the bottom of the shim, in the `DETAIL` group. Code: "A private span" in `references/hook-patterns.md`. |
| A phase other trainers have too | Tell the user it belongs in the Lens registry: a span in `src/nemo/lens/semconv/model/` of the Lens repo, then a row in `references/onelogger_span_map.json`. That is a separate Lens pull request, not part of this migration. Until it merges, use the row above. |
| Timed in another process than the trainer (a launcher, a submit script) | Stop on this timer and ask the user. That process needs its own `telemetry.setup()` call and is not a rank, and this shim's `setup()` would report it as rank 0. |

Never give such a timer an `nv.dl.*` name: lens-monitor and the dashboards read
registered names only, and `check_migration.py` rejects an `nv.dl.` literal in the shim.

Tell the user what a private span costs before they agree:

- It is in the traces, and nothing that reads registry names (lens-monitor, the goodput
  dashboards) uses it.
- It is off by default. `DETAIL` is in the `profiling` preset only. To get it without the
  per-iteration spans, name the group next to a preset:
  `<ENV_PREFIX>_SPAN_GROUPS=default,<NAMESPACE>.detail`.
- Put it in the `JOB` group instead only when the user asks for it to be always on:
  every user of the codebase then exports that span under `default`.

### Confirm before editing

Steps 3 and 4 write to the user's training code: one new file at `<SHIM_PATH>` and one
or two lines at every hook. State that, and get the user's yes on the hook map and the
four names first, unless they already asked for exactly this change. A wrong namespace
or prefix is baked into every launch script later, so it is cheap to fix only now.

### Step 3 — Keep a baseline, then write the shim

```bash
BASELINE_DIR="$(mktemp -d)" && cp -R <TARGET_PATH> "$BASELINE_DIR/baseline" && echo "$BASELINE_DIR/baseline"
```

The printed path is `<BASELINE_PATH>`. Step 5 compares against it to prove no OneLogger
call was lost.

```bash
python3 "${CLAUDE_SKILL_DIR}/scripts/render_shim.py" --namespace <NAMESPACE> --env-prefix <ENV_PREFIX> --service-name <SERVICE_NAME> --out <SHIM_PATH>
```

Do not edit the generated helpers: they set the attributes the registry requires, and
check the span group before building anything. A helper the package needs beyond them
goes below the marker at the bottom of the file.

### Step 4 — Add a helper next to each OneLogger call

Read `references/hook-patterns.md` now; it has the code for every case. Work down the
inventory rows:

| Inventory row | Edit |
|---|---|
| `app_run` | `telemetry.setup(...)` right after `on_app_start`, on every rank; `telemetry.shutdown()` in a `finally` around the training body |
| `model_init`, `dataloader_init` | `with telemetry.<helper>():` around the pair, both inside one `with telemetry.startup_span():` that closes before the loop |
| `load_checkpoint` | `with telemetry.checkpoint_load_span(...):` around the pair, where the load already is. The span is a root, not a child of `nv.dl.training.startup`; the helper opens it as one even while `startup_span` is open, so do not move the load |
| `app_train_loop` | `with telemetry.loop_pass_span(step):` as the outermost statement of the loop **body** |
| `train_iterations` | `with telemetry.iteration_span(step, is_first=...):` from the data fetch to the end callback; `forward_backward_span()` and `optimizer_step_span()` inside it where the two phases are separate statements |
| `save_checkpoint` | `with telemetry.checkpoint_save_span(step):` around the pair |
| `save_checkpoint_success` | `telemetry.note_checkpoint_durable(step)` on the next line; `telemetry.checkpoint_finalize(step)` once per loop pass, after the save block |
| `validation_loop`, `validation_iterations` | `with telemetry.evaluate_span(step):` and `with telemetry.evaluate_step_span():` around the pairs |
| `gap` rows | No edit |
| A private span agreed in Step 2 | Write its helper below the shim's marker, then `with telemetry.<helper>():` around the pair, or `begin`/`end` when the pair is `split` |
| pairing `split` | `telemetry.begin(telemetry.<helper>, ...)` before the start callback and `telemetry.end(telemetry.<helper>)` after the end callback |

The rules, each with its reason:

- **Leave every OneLogger line as it is**, apart from indentation. OneLogger still feeds
  the W&B dashboards; this change adds a second signal and must not alter the first.
- **Do not copy OneLogger's rank-0 guard** (`enable_for_current_rank`). Lens exports from
  every rank and the collector filters by `nv.dl.rank`; a guard would hide every other
  rank's time.
- **Use the global optimizer step** for every `step` argument, the same number for the
  iteration, the checkpoint and the evaluation of that step. lens-monitor joins on it.
- **Build nothing for telemetry.** No f-string, dict, `.item()` or `cuda.synchronize()`
  in a helper's arguments: arguments are evaluated on every iteration even when
  telemetry is off.
- **Keep the diff minimal.** Re-indent under a new `with`; do not reorder, rename or
  reformat anything else. A reviewer must be able to see that training is unchanged.

Then add `nemo-lens` to the project's packaging as an **optional** extra only, and
document `<ENV_PREFIX>_ENABLED` and `<ENV_PREFIX>_SPAN_GROUPS` where the project documents
its launch environment.

### Step 5 — Verify the structure

```bash
python3 "${CLAUDE_SKILL_DIR}/scripts/check_migration.py" <TARGET_PATH> --shim <SHIM_PATH> --baseline <BASELINE_PATH>
```

Healthy output:

```text
check_migration: examples/onelogger-migration/after (shim: examples/onelogger-migration/after/telemetry.py)
PASS  shim-only-importer  telemetry.py is the only module importing nemo.lens or opentelemetry
PASS  no-literal-names    no "nv.*" name is typed as a string literal
PASS  hooks               10 OneLogger call site(s) have their Lens helper
PASS  onelogger-kept      23 OneLogger call(s), 23 in the baseline
--- 0 failure(s): PASS
```

Add `--all-receivers`, or `--not-onelogger <FILE>` for each file, exactly as decided for
`UNSCANNED FILES` in Step 1.

Success means the last line ends in `PASS` and the two numbers on the `onelogger-kept`
line are equal. Fix every `FAIL` line and run it again. Then answer
`references/review-checklist.md`, which covers what the script cannot see.

### Step 6 — Verify the behaviour

First, the shim must load with Lens absent, because most users of the code will not have
it. This prints `False`:

```bash
python3 -c "import sys, runpy; sys.modules['nemo.lens'] = None; print(runpy.run_path('<SHIM_PATH>')['_AVAILABLE'])"
```

Second, run training with no telemetry variable set. It must behave as it did before the
change: same log lines, same checkpoints.

```bash
<TRAIN_COMMAND>
```

Third, run it with the console exporter and count the spans by name:

```bash
<ENV_PREFIX>_ENABLED=1 <ENV_PREFIX>_EXPORTER=console <ENV_PREFIX>_SPAN_GROUPS=per_step <TRAIN_COMMAND> > <LOG_PATH> 2>&1
```

```bash
grep -o '"name": "nv[^"]*"' <LOG_PATH> | sort | uniq -c
```

Healthy output, here for 20 iterations with a save every 10 and one evaluation of 4
batches:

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

Success means: `iter_block`, `iteration` and `checkpoint.save.finalize` each equal the
number of optimizer steps the run made; `checkpoint.save` equals the number of saves;
every name starts with `nv.dl.` or `nv.<NAMESPACE>.`; and every span the hook map
promised is present. A span that is missing means its hook never ran in this short run,
or is not wrapped: make the save and evaluation intervals small enough to fire before
concluding the latter. When the hook map has a private span, run the third command with
`<ENV_PREFIX>_SPAN_GROUPS=profiling`: the `DETAIL` group is off under `per_step`, so the
span would be absent for that reason alone.

## Output

Report back in exactly this format:

```markdown
## OneLogger → Lens migration: <TARGET_PATH>

Shim: <SHIM_PATH> · namespace `<NAMESPACE>` · env prefix `<ENV_PREFIX>` · service `<SERVICE_NAME>`

### Hook map
| OneLogger timer | Match | Call site | Lens span | Helper |
|---|---|---|---|---|

### Private spans
| OneLogger timer | Span name | Group | Helper | How to enable |
|---|---|---|---|---|

### Not migrated
| OneLogger timer or config key | Why | Where its time or value is now |
|---|---|---|

### Verification
| Check | Result |
|---|---|
| check_migration.py | PASS / FAIL (which checks) |
| Review checklist | N/14 PASS |
| Shim loads without Lens | PASS / FAIL / not run |
| Run with telemetry off | unchanged / changed / not run |
| Console-exporter run | span counts match / mismatch / not run |

### Span counts
<the `uniq -c` table from Step 6, or "not run">

### To enable
<the environment variables to add to the launch script>

### Open items
- <each FAIL, each "not run" with its reason, each question for the user>
```

## Examples

**Example 1 — the bundled dummy workload**

User: "migrate examples/onelogger-migration/before to Lens spans"
Agent runs `find_onelogger_calls.py examples/onelogger-migration/before` → 12 timers
(7 exact, 2 partial, 2 gap, 1 derived), all `same-scope`. It proposes the hook map with
namespace `example` and prefix `EXAMPLE_OTEL`, and after the user's yes renders the shim
and adds the helpers. `check_migration.py` ends `0 failure(s): PASS` with 23 OneLogger
calls kept, and the console run shows the span counts above. The result is
`examples/onelogger-migration/after/` in the Lens repo.

**Example 2 — nothing to migrate**

User: "port the onelogger instrumentation in src/eval_service to otel"
Agent runs Step 1 → `OneLogger call sites: 0`, and `--all-receivers` finds none either.
It reports that the package has no OneLogger callbacks, renders no shim and edits
nothing. It points to the Lens docs for instrumenting code from scratch.

**Example 3 — a mapping question**

User: "what span do i use for on_optimizer_init_start?"
Agent answers from Answer-First Facts: none. The timer is a gap; its time is inside
`nv.dl.training.startup.model_init` when the optimizer is built with the model, else
inside `nv.dl.training.startup`. It runs nothing and suggests no new name.

**Example 4 — a timer the codebase added itself**

User: "we also time the env setup with our own on_env_setup_start/end, which span is that?"
Agent runs Step 1 → `UNMAPPED TIMERS` lists `env_setup`. It answers that the registry
has no span for it, asks whether other trainers have the same phase, and proposes
`nv.mytrainer.env_setup` in the `detail` group, enabled with
`MYTRAINER_OTEL_SPAN_GROUPS=default,mytrainer.detail`. It says the dashboards will not
read it. It suggests no `nv.dl.*` name and edits nothing until the user answers.

## Troubleshooting

| Error text (exact) | Cause | Next step |
|---|---|---|
| `refusing to overwrite existing <SHIM_PATH> (pass --force)` | A file is already at `<SHIM_PATH>` | Read it. If it is an earlier shim, keep it and skip the render. If it is unrelated code, use `<TARGET_PATH>/lens_telemetry.py`. |
| `is not inside` … `and the function has no begin(` | A OneLogger start callback has no helper around it | Add the `with` from Step 4, or `begin`/`end` when the pair is `split` |
| `no shutdown() in a finally block` | `shutdown()` is missing or not on every exit path | Wrap the training body in `try/finally` |
| `in a file that never mentions one_logger: not checked` | A file calls OneLogger-style callbacks on an object and the check left it out | Decide it as in Step 1's `UNSCANNED FILES` row: `--all-receivers` when the object is OneLogger's, `--not-onelogger <FILE>` when it is not |
| `literal "nv.dl.` | A span or attribute name was typed in training code | Replace it with a shim helper; a name the shim lacks goes in a helper below its marker |
| `call(s) in the baseline,` … `now` | A OneLogger call was removed or duplicated | Restore the line from `<BASELINE_PATH>` |
| `nemo-lens is installed but lacks nemo.lens.semconv.spans; telemetry is disabled.` | Lens predates the span registry | Install a Lens revision that has `nemo/lens/semconv/spans.py` |
| `OpenTelemetry SDK is required for telemetry export but is not installed.` | `nemo-lens` is installed without its `sdk` extra and telemetry is enabled | Install `nemo-lens[sdk]` where training runs, then rerun the Prerequisites check command |
| `setup_telemetry() has already been initialised for this process.` | Two modules set up Lens | Find the second importer with Step 5's `shim-only-importer` check and remove it |
| `Overriding of current TracerProvider is not allowed` | Something installed an OTel provider before `setup()` | Call `telemetry.setup()` before any other OTel initialisation; one process sets the provider once |
| The console log has no `"name": "nv` line | Telemetry is not enabled, or Lens is not installed where training runs, so the shim is a no-op | Check `<ENV_PREFIX>_ENABLED=1` reached the process, then the Prerequisites check command |
| Startup, checkpoint and evaluate spans appear, `iteration` does not | `<ENV_PREFIX>_SPAN_GROUPS` is still `default` | Set it to `per_step` |
| A private `nv.<NAMESPACE>.*` span does not appear | Its `DETAIL` group is off under `default` and `per_step` | Add `<NAMESPACE>.detail` to `<ENV_PREFIX>_SPAN_GROUPS`, or set it to `profiling` |

The mapping and the sample outputs were last verified on 2026-12-09 against Lens commit
`865f5a8`. Re-check them from a Lens checkout with
`pytest tests/test_skill_onelogger_migration.py tests/test_example_onelogger_migration.py`.
