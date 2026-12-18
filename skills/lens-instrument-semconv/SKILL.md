---
name: lens-instrument-semconv
description: Audits a training codebase against the Lens semconv span registry, adds the missing spans, and reports where code and registry differ.
when_to_use: A training or rollout codebase that should emit every span the Lens semantic conventions register for its workload class (pre-training nv.dl.*, post-training rl.* for SFT, GRPO or PPO, gym.*); 'instrument this trainer with the semconv spans', 'which semconv spans are we missing', 'make our RL loop emit rl.sc.step and rl.bucket', 'fully migrate to OTel', 'does our instrumentation match the semconv', 'validate our spans against the registry', 'why is goodput empty for this framework'. Not for: only adding spans beside existing OneLogger callbacks (lens-migrate-onelogger, which is stage one of this); adding or renaming a registry name (src/nemo/lens/semconv/model/README.md in the Lens repo); reviewing a Lens diff (lens-review); removing OneLogger calls, which this skill never does.
license: Apache-2.0
metadata:
  author: rexhuang <shangjuih@nvidia.com>
  tags: [lens, opentelemetry, semconv, instrumentation, post-training, goodput]
---

# Instrument a framework with the Lens semconv spans

## Purpose

The Lens semantic conventions register one span name for each unit of work of a training
run, with a description of what the span bounds and, for post-training, the goodput
bucket its time is charged to. Dashboards and lens-monitor read those names and trust
those descriptions. This skill makes a codebase match them, in three stages:

1. **Classify and audit.** Decide the workload class, then list every registered span of
   that class as instrumented or missing. Nothing is edited.
2. **Instrument.** Add the missing spans through one shim module. Where the code's shape
   cannot hold a span, change the code, after asking.
3. **Validate.** Compare what each span really bounds with what the registry says, and
   report every difference, every span that is not or cannot be emitted, and every
   change made to the user's code.

A span that is emitted under the right name and bounds something else is worse than a
missing one: the data is read with the registry's meaning and is wrong without an error.
Stage 3 exists for that, and a small difference is reported the same as a large one.

## Answer-First Facts

- Five profiles: `pretraining` (`nv.dl.*`), `sft`, `rl-grpo`, `rl-ppo` (`rl.*`) and `gym`
  (`gym.*`). `references/workload_profiles.json` holds, per profile, each unit of work
  and the registered name it is emitted under.
- A span is only ever emitted under a name the registry holds. No name is invented and
  no existing name is renamed: lens-monitor scores goodput by name, so a rename lowers
  the measured goodput without an error.
- The `rl.*` names are spelled for NeMo-RL's loops (`rl.sc.*` is its single controller,
  `rl.sft_v2.*` its SFT loop). Another framework emits the same names, and the report
  says the name is narrower than the framework. A unit with no fitting name
  (`no registered name` in the audit) is reported, not named.
- A post-training leaf span carries `rl.bucket` (`productive`, `overhead` or `idle`); an
  umbrella carries none. The shim helper sets it from the registry. A call site cannot
  choose it, so two spans of one kind cannot disagree.
- A span inside a validation pass (`rl.grpo.evaluate`, `rl.ppo.evaluate`) is charged to
  `overhead` whatever its own bucket. The helpers do this.
- OneLogger calls, where there are any, stay as they are.
- The registry snapshot the scripts read is `references/semconv_catalog.json`, generated
  2026-12-15 from the Lens model (74 spans, 2 events). Refresh it with
  `python3 "${CLAUDE_SKILL_DIR}/scripts/build_catalog.py"`.
- Telemetry is off until `<ENV_PREFIX>_ENABLED=1`. Per-step spans, which every
  post-training bucket rollup needs, also need `<ENV_PREFIX>_SPAN_GROUPS=per_step`.

## Prerequisites

| Requirement | Version | Check command |
|---|---|---|
| `python3` | ≥ 3.9 (the scripts use the standard library only) | `python3 --version` |
| The `lens-migrate-onelogger` skill next to this one, for a codebase with no shim yet | has `scripts/render_shim.py` | `ls "${CLAUDE_SKILL_DIR}/../lens-migrate-onelogger/scripts/render_shim.py"` |
| `nemo-lens[sdk]` in the training environment, for Step 7 only | has `nemo.lens.semconv.spans` and the OpenTelemetry SDK | `python3 -c "import nemo.lens.semconv.spans, opentelemetry.sdk"` |
| `pyyaml`, only to refresh the registry snapshot | any | `python3 -c "import yaml"` |

Per-user settings: none. The scripts read no environment variable and no credential.
Without `nemo-lens`, Steps 1–6 and 8 still work; report Step 7 as not run and mark every
row of the report `static only`. Plain `nemo-lens` without the `sdk` extra is not enough
for Step 7: `telemetry.setup()` raises as soon as `<ENV_PREFIX>_ENABLED=1` is set.

## Inputs

| Placeholder | Meaning | Where to get it | Example |
|---|---|---|---|
| `<TARGET_PATH>` | The directory of the code to instrument (for a single script, its folder) | The path the user named; else the folder holding the training entry point | `src/mytrainer` |
| `<PROFILE>` | The workload class | Step 1's `candidate profile:` line, confirmed by the user | `rl-grpo` |
| `<SHIM_PATH>` | The telemetry shim, existing or to be written | A module Step 2 lists as importing `nemo.lens`; else `<TARGET_PATH>/telemetry.py` | `src/mytrainer/telemetry.py` |
| `<NAMESPACE>` | Span-group namespace, lowercase letters, digits, `_` | `NAMESPACE = ` in an existing shim; else the package's import name | `mytrainer` |
| `<ENV_PREFIX>` | Prefix of the environment variables that turn telemetry on | `ENV_PREFIX = ` in an existing shim; else `<NAMESPACE>` in upper case plus `_OTEL` | `MYTRAINER_OTEL` |
| `<BASELINE_PATH>` | Copy of `<TARGET_PATH>` from before the edits | The path Step 4 prints | `/tmp/tmp.Xk3/baseline` |
| `<TRAIN_COMMAND>` | A short run in which a save and a validation both fire | The project's README or launcher; ask the user if unclear | `python train.py --steps 20 --save-interval 10` |
| `<LOG_PATH>` | File the console exporter's output is written to | Default `lens_console.log` in the current directory | `lens_console.log` |
| `<SPAN_NAME>` | A registered span name | The `Span` column of the Step 2 table | `rl.sc.policy_training` |

## Instructions

### Step 1 — Classify the workload (read-only)

```bash
python3 "${CLAUDE_SKILL_DIR}/scripts/classify_workload.py" <TARGET_PATH>
```

It prints the evidence (optimizer updates, rollouts, rewards, GRPO or PPO vocabulary,
fine-tuning vocabulary, environment code, names of a class already in the code) and one
`candidate profile:` line per class the evidence supports. Then open two or three of the
locations it lists: the counts are leads, and the loop itself decides.

| Step 1 shows | Do |
|---|---|
| One `candidate profile:` | That is `<PROFILE>`. Continue with Step 2. |
| Several candidates | The tree holds several workloads (a framework with a GRPO loop and an SFT loop). Ask the user which to do, then run Steps 2–8 once per profile, or narrow `<TARGET_PATH>` to one loop. |
| `rl (algorithm not identified)` | The loop is reinforcement learning and the code does not say which. Ask the user: GRPO or PPO. Do not guess: the two profiles name different reward and validation spans. |
| `no candidate profile` (exit 3) | Stop. This is not a training or rollout workload. Report that and edit nothing. |
| The candidate contradicts what the user said | Say what the evidence shows and ask. The user's answer wins. |

### Step 2 — Audit against the registry (read-only)

```bash
python3 "${CLAUDE_SKILL_DIR}/scripts/audit_spans.py" <TARGET_PATH> --profile <PROFILE> --shim <SHIM_PATH>
```

Leave `--shim <SHIM_PATH>` out when the code has no module that holds span helpers. A
shim rendered by `lens-migrate-onelogger` is recognised without the flag and a `note:`
line names it. Any other helper module (the framework's own telemetry file) must be
passed: read as ordinary code, each helper it defines makes its span read as
`instrumented` whether or not anything calls it. It
prints one row per unit of work with its registered span, bucket and status, then the
span names the code emits that the registry does not hold, then the modules that import
`nemo.lens` or `opentelemetry`.

Read every row before showing the table:

| A row says | Do |
|---|---|
| `instrumented`, evidence `template …` | Open the line. If the template cannot produce that name, rerun with `--missing '<SPAN_NAME>=<why>'`. |
| `missing`, with `the template … can produce any name: read it` | Open the line. If it does emit the span, rerun with `--instrumented '<SPAN_NAME>=<file:line>'`. |
| `missing`, `Expect` is `if (n)` | Read condition `(n)` under the table and the code. If the code does not do that work, rerun with `--not-applicable '<SPAN_NAME>=<what the code does instead>'`. Never mark a `core` row not applicable without the user's yes. |
| `instrumented under an unregistered name` | Keep the existing name. Carry the row into the report's Differences table. Do not add a second span with the registered name around the same work: the time would be exported twice. |
| `no registered name` | Nothing to add. Carry the row into "Not instrumented". |
| `missing` and `emitted by the launch script` | The span is emitted by the scheduler script, not Python. See "Launch spans" in `references/instrumentation-patterns.md`. |

Rerun the command with every override flag at once, so that the last table is the one
the report uses.

### Step 3 — Show the table and the plan

Show the user, before editing anything:

1. the workload class and the evidence for it, in two lines;
2. the audit table exactly as printed, and the "not in the registry" table;
3. for each `missing` row to be instrumented: the helper and the `file:line` it goes
   around (from `references/instrumentation-patterns.md`);
4. each **change to the user's code** that a span needs, with the reason (Step 5 lists
   what is allowed);
5. each row that will stay uninstrumented, with the reason;
6. `<NAMESPACE>`, `<ENV_PREFIX>` and `<SHIM_PATH>`.

### Confirm before editing

Steps 4 and 5 write to the user's training code: the shim at `<SHIM_PATH>`, one line per
span, and the code changes listed in point 4. State that and get the user's yes on the
table, the plan and each code change first, unless they already asked for exactly this.
A user who asked only "what are we missing" gets Steps 1–3 and the report, with no edit.

### Step 4 — Keep a baseline, then extend the shim

```bash
BASELINE_DIR="$(mktemp -d)" && cp -R <TARGET_PATH> "$BASELINE_DIR/baseline" && echo "$BASELINE_DIR/baseline"
```

The printed path is `<BASELINE_PATH>`. With a shim already at `<SHIM_PATH>`:

```bash
python3 "${CLAUDE_SKILL_DIR}/scripts/extend_shim.py" --shim <SHIM_PATH> --profile <PROFILE>
```

With none, render one and extend it in the same command:

```bash
python3 "${CLAUDE_SKILL_DIR}/scripts/extend_shim.py" --shim <SHIM_PATH> --profile <PROFILE> --create --namespace <NAMESPACE> --env-prefix <ENV_PREFIX>
```

It prints `added <helper>() → <span>` for each helper it wrote and `kept` for each the
shim already had. Do not edit between the two `lens-instrument-semconv` markers: the
region is regenerated, and the helpers set the bucket and the required attributes from
the registry. One process has one shim: a second module that imports `nemo.lens` would
register the span groups twice.

### Step 5 — Add each missing span

Read `references/instrumentation-patterns.md` now. For each `missing` row the user
agreed to, put its helper around the work the registry describes. Print that description
first; it is what Step 8 compares against:

```bash
python3 "${CLAUDE_SKILL_DIR}/scripts/describe_span.py" --profile <PROFILE> <SPAN_NAME>
```

The rules, each with its reason:

- **Call a helper; never type a name.** A typed name drifts from the registry and fails
  nowhere.
- **A bucketed span never wraps another bucketed span.** A rollup sums durations by
  bucket with no notion of nesting, so the inner time would count twice. Make them
  siblings, or leave the outer one an umbrella.
- **One iteration number everywhere.** Pass the same global step to the step span, its
  phases, the checkpoint and the validation of that step.
- **Build nothing for telemetry.** No f-string, dict, `.item()` or device sync in a
  helper's arguments: arguments are evaluated on every step even when telemetry is off.
- **Keep the diff minimal.** Re-indent under a new `with`; reorder and rename nothing
  else.
- **Leave every existing span and every OneLogger call as it is.**

When the code cannot hold a span as it is (two units inside one call, a unit split
across threads, a unit that starts before telemetry is up), the table "When the code
must change" in `references/instrumentation-patterns.md` gives the allowed change for
each shape. Make only changes the user agreed to in Step 3; if a new one turns up, stop
and ask. Record each one for the report: `file:line`, what changed, for which span.
A unit that would need a change to third-party code, or one that cannot keep the
training result identical, is **not** instrumented: it goes to "Cannot instrument" with
the reason.

Then, when the codebase had no shim before: call `telemetry.setup(...)` once per process
before the first span and `telemetry.shutdown()` in a `finally`, and add `nemo-lens` to
the project's packaging as an **optional** extra.

### Step 6 — Verify the structure

```bash
python3 "${CLAUDE_SKILL_DIR}/scripts/audit_spans.py" <TARGET_PATH> --profile <PROFILE> --shim <SHIM_PATH>
```

Pass the same override flags as in Step 2. Healthy output for the bundled example ends:

```text
summary: instrumented 12, instrumented under an unregistered name 0, missing 0, no registered name 1, not applicable 15

Emitted and not in the registry: none

telemetry importers outside the helper modules: none
```

Success means: every row Step 3 promised reads `instrumented` with evidence
`helper call`; `missing` is 0 or each remaining one is in the report; the last line reads
`none`. Then the shim must load with Lens absent, because most users of the code will
not have it. This prints `False`:

```bash
python3 -c "import sys, runpy; sys.modules['nemo.lens'] = None; print(runpy.run_path('<SHIM_PATH>')['_AVAILABLE'])"
```

When the code has OneLogger calls, also run stage one's check, which proves none was
lost:

```bash
python3 "${CLAUDE_SKILL_DIR}/../lens-migrate-onelogger/scripts/check_migration.py" <TARGET_PATH> --shim <SHIM_PATH> --baseline <BASELINE_PATH>
```

### Step 7 — Run it and compare the spans with the registry

First run with no telemetry variable set. The run must behave as it did before the
change: same log lines, same checkpoints. This matters most when Step 5 changed code.

```bash
<TRAIN_COMMAND>
```

Then run with the console exporter and every span group on:

```bash
<ENV_PREFIX>_ENABLED=1 <ENV_PREFIX>_EXPORTER=console <ENV_PREFIX>_SPAN_GROUPS=profiling <TRAIN_COMMAND> > <LOG_PATH> 2>&1
```

```bash
python3 "${CLAUDE_SKILL_DIR}/scripts/validate_spans.py" --profile <PROFILE> --log <LOG_PATH> --namespace <NAMESPACE>
```

Healthy output, here for the bundled example (20 steps, a save every 10, a validation
every 5):

```text
profile: rl-grpo   spans in the log: 213

PASS names                213 spans, 12 names, all registered or private
PASS required-attributes  every required attribute is present
PASS bucket               every rl.bucket value matches the registry
PASS bucket-nesting       no bucketed span wraps another in one process
PASS parents              every span sits under the parent its profile row names

INFO counts (step span `rl.sc.step`: 20)
          1  rl.sc.job
         20  rl.sc.step
         24  rl.grpo.reward_calculation
```

Success means five `PASS` lines. For each `DIFF` line: fix the instrumentation and run
again, or, when the code is right and simply differs from the registry, copy the line
into the Differences table. Then read the two `INFO` blocks: a count that is not the
step count needs a reason (24 reward spans for 20 steps: 4 are inside validation), and
each span under `not emitted in this run` is either not applicable, not reached by this
short run, or not instrumented. Say which.

### Step 8 — Compare each span's meaning with the registry

The scripts cannot see what a `with` block encloses. For every span the code emits, old
and new, print the registry's text and answer `references/validation-checklist.md`
against the code:

```bash
python3 "${CLAUDE_SKILL_DIR}/scripts/describe_span.py" --profile <PROFILE>
```

Record every "no" as one row of the Differences table, with what a reader of the data
would get wrong. Do not drop a difference for being small: a span that includes the
data fetch where the registry says it does not shifts every duration by that amount.
Add one row for each `narrower` line the command prints for an emitted span.

## Output

Report back in exactly this format:

```markdown
## Semconv instrumentation: <TARGET_PATH>

Workload: <PROFILE> (<the evidence, one line>) · Shim: <SHIM_PATH> · namespace `<NAMESPACE>` · env prefix `<ENV_PREFIX>`

### 1. Checklist
| Unit of work | Span (registered name) | Bucket | Before | After | Where |
|---|---|---|---|---|---|

### 2. Differences from the semconv
| Span | The semconv says | The code does | Effect on reading the data |
|---|---|---|---|

### 3. Not instrumented, or cannot be
| Unit of work / span | Status | Reason | What would make it possible |
|---|---|---|---|

### 4. Changes to your code
| File:line | Change | For which span | How the unchanged behaviour was checked |
|---|---|---|---|

### Verification
| Check | Result |
|---|---|
| Audit after the edits | N instrumented, N missing |
| Shim loads without Lens | PASS / FAIL / not run |
| Run with telemetry off | unchanged / changed / not run |
| validate_spans.py | 5 PASS / which DIFF / not run (static only) |
| Meaning checklist | N spans checked, N differences |

### To enable
<the environment variables to add to the launch script>

### Open items
- <each DIFF left, each "not run" with its reason, each question for the user>
```

Status in table 3 is one of `not applicable`, `no registered name`, `not instrumented`,
`cannot instrument`. A table with no row says `none`; do not leave one out.

## Examples

**Example 1 — the bundled toy RL loop**

User: "instrument examples/post-training-instrumentation/before with the semconv spans"
Agent runs Step 1 → `candidate profile: rl-grpo`. Step 2 lists 27 `missing` and 1
`no registered name`. It shows the table, proposes 12 spans, marks 15 conditional rows
not applicable (no reference model, no queue, no separate generation workers), and
names two code changes: split `Policy.update` into `gradients` and `apply`, and pass the
step to `validate`. After the user's yes it renders the shim with
`--create --namespace toyrl --env-prefix TOYRL_OTEL`, adds the helpers, and Step 7 ends
with five `PASS`. The report's Differences table has four rows. The result is
`examples/post-training-instrumentation/after/` in the Lens repo, and its README holds
the full report.

**Example 2 — an audit only**

User: "which semconv spans is our trainer missing? don't change anything"
Agent runs Steps 1–3 on the trainer (a stage-one shim exists): 13 instrumented and 15
missing, among them the checkpoint sub-spans, `startup.arg_parse` and the objective
event, whose helper exists and is never called. It reports the table and the plan and
edits nothing.

**Example 3 — not a training workload**

User: "add the semconv spans to src/eval_service"
Step 1 exits 3 with `no candidate profile`. The agent reports that the package has no
optimizer update and no episodes, names no profile, renders no shim and edits nothing.

**Example 4 — a loop that already emits its own names**

User: "does our GRPO loop match the semconv?"
Step 2 shows `rl.sc.step` as `instrumented under an unregistered name` (`rl.grpo.step`).
The agent keeps the name, adds no second span, and reports the row under Differences:
lens-monitor reads `rl.sc.step`, so this loop's steps are not counted until the name is
registered or the scorer learns it. It suggests a registry pull request, not a rename.

## Troubleshooting

| Error text (exact) | Cause | Next step |
|---|---|---|
| `no candidate profile: no optimizer update and no episodes` | The target is not a training or rollout workload, or `<TARGET_PATH>` points at the wrong folder | Check the path with the user; otherwise stop and report |
| `not a shim rendered by lens-migrate-onelogger (missing:` | `<SHIM_PATH>` is another kind of module (the framework's own telemetry file) | Do not extend it. Pass it to the audit as `--shim`, write the helpers the framework's own way, and say so in the report |
| `the shim template ships with the lens-migrate-onelogger skill` | That skill is not installed next to this one | Install it (the Prerequisites check command), then repeat |
| `helper name` … `is already taken by another function in the shim` | A package-specific helper has the name a generated one needs | Rename the package's helper and its call sites, then repeat |
| `is not a file. To render a new shim there, pass --create` | No shim at `<SHIM_PATH>` | Add `--create --namespace <NAMESPACE> --env-prefix <ENV_PREFIX>` |
| `OpenTelemetry SDK is required for telemetry export but is not installed.` | `nemo-lens` is installed without its `sdk` extra and telemetry is enabled | Install `nemo-lens[sdk]` where the run happens, then rerun the Prerequisites check command |
| `no spans in` … `Run with <ENV_PREFIX>_ENABLED=1` | Telemetry was off, Lens is not installed where the run happened, or the process exited without `telemetry.shutdown()` | Check the variable reached the process, then the Prerequisites check command, then the `finally` |
| `the installed nemo-lens registers other span names than this skill's catalog` | The snapshot is older or newer than the installed Lens | `python3 "${CLAUDE_SKILL_DIR}/scripts/build_catalog.py"`, then repeat the step |
| `not parsed, so not audited (newer syntax than this interpreter` | `python3` is older than the code | Rerun the same command with the project's own interpreter |
| `DIFF bucket` … `registry says 'productive'` inside a validation pass | The reward or update helper ran outside the `evaluate` helper's `with` | Move the validation code inside `with telemetry.rl_<algorithm>_evaluate_span(step):` |
| `DIFF bucket-nesting` | A bucketed helper wraps another one | Make them siblings (Step 5, second rule) |
| Step and phase spans are absent, job and checkpoint spans are present | `<ENV_PREFIX>_SPAN_GROUPS` is still `default` | Set it to `per_step`, or `profiling` for the per-item spans too |

The profiles and the sample outputs were last verified on 2026-12-15 against the Lens
registry at commit `063bd47`. Re-check them from a Lens checkout with
`pytest tests/test_skill_instrument_semconv.py tests/test_example_post_training_instrumentation.py`.
