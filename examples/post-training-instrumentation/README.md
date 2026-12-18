# Semconv instrumentation example (post-training)

A before/after pair showing what the [`lens-instrument-semconv`](../../skills/lens-instrument-semconv/SKILL.md)
skill does to a reinforcement learning loop that has no telemetry: it decides the
workload class, lists the registered spans the loop lacks, adds them, and reports where
the loop and the registry differ.

| Path | What it is |
|---|---|
| `before/train.py` | A GRPO-style loop on a toy policy: rollouts, a reward, a per-prompt baseline, a policy update, checkpoints, validation. Standard library only; runs in well under a second. |
| `after/train.py` | The same loop after the skill ran with the `rl-grpo` profile. Each unit of work sits inside a helper from `telemetry.py`. |
| `after/telemetry.py` | The shim: the template of `lens-migrate-onelogger` (`--namespace toyrl --env-prefix TOYRL_OTEL`) plus the helpers `extend_shim.py` generated for the profile. It is the only module that imports `nemo.lens`, and a no-op when Lens is not installed. |

```bash
diff -u examples/post-training-instrumentation/before/train.py examples/post-training-instrumentation/after/train.py
```

## Run it

Telemetry off, the loop runs exactly as before:

```bash
python examples/post-training-instrumentation/after/train.py --ckpt-dir /tmp/toy-rl
```

With the console exporter and every span group on, then checked against the registry:

```bash
TOYRL_OTEL_ENABLED=1 TOYRL_OTEL_EXPORTER=console TOYRL_OTEL_SPAN_GROUPS=profiling python examples/post-training-instrumentation/after/train.py --ckpt-dir /tmp/toy-rl > lens_console.log 2>&1
```

```bash
python3 skills/lens-instrument-semconv/scripts/validate_spans.py --profile rl-grpo --log lens_console.log --namespace toyrl
```

To run it under Slurm and export to a collector, `train_toy_rl.sbatch` wraps
`after/train.py` in the launch layer of
[`../pytorch-training/train_pytorch.sbatch`](../pytorch-training/train_pytorch.sbatch): it
emits the `nv.dl.launch` trace, then trains to step 10 and resumes to step 20. Edit the
lines marked `[EDIT]` first.

## The report the skill produced

### Semconv instrumentation: examples/post-training-instrumentation/before

Workload: rl-grpo (optimizer update + rollouts + reward + GRPO vocabulary) · Shim: `after/telemetry.py` · namespace `toyrl` · env prefix `TOYRL_OTEL`

#### 1. Checklist

| Unit of work | Span (registered name) | Bucket | Before | After | Where |
|---|---|---|---|---|---|
| rl.job | `rl.sc.job` | — | missing | instrumented | `train.py`, around the loop |
| rl.startup | `rl.startup` | — | missing | instrumented | `train.py`, policy build and restore |
| rl.model_load | `rl.policy.load_model` | — | missing | instrumented | `train.py`, `Policy(...)` |
| rl.step | `rl.sc.step` | — | missing | instrumented | `train.py`, loop body |
| rl.step.reward | `rl.grpo.reward_calculation` | productive | missing | instrumented | `train.py`, the baselines; `validate` |
| rl.step.advantage | `rl.sc.advantage_calculation` | overhead | missing | instrumented | `train.py`, the advantages |
| rl.step.prepare | `rl.sc.training_prep` | overhead | missing | instrumented | `train.py`, the batch |
| rl.step.update | `rl.sc.policy_training` | productive | missing | instrumented | `train.py`, `policy.gradients` |
| rl.step.optimizer_step | `rl.sc.policy_optimizer_step` | productive | missing | instrumented | `train.py`, `policy.apply` |
| rl.rollout | `rl.sc.generate_and_push` | — | missing | instrumented | `train.py`, one per prompt group |
| rl.checkpoint.save | `rl.sc.checkpointing` | overhead | missing | instrumented | `train.py`, `save_checkpoint` |
| rl.evaluate | `rl.grpo.evaluate` | — | missing | instrumented | `train.py`, `validate` |

The other 16 rows of the profile are in table 3.

#### 2. Differences from the semconv

| Span | The semconv says | The code does | Effect on reading the data |
|---|---|---|---|
| `rl.sc.job`, `rl.sc.step` and the five other `rl.sc.*` spans | Spans of NeMo-RL's single-controller loop | Emitted by another loop; the registry has no framework-neutral name | A query on `rl.sc.*` returns this framework's runs with NeMo-RL's. Tell them apart by `service.name`, not by span name. |
| `rl.sc.generate_and_push` | Generating one prompt group's rollouts and pushing them to the transfer queue, on the rollout pump's clock, one span per dispatch attempt | Generation only, there is no queue. It runs synchronously inside the step, and the attempt is always 0. | The span is a child of `rl.sc.step` here and outside it in NeMo-RL. Generation is inside the step's duration and, being an umbrella, in no bucket: a step's bucketed time is shorter than the step by the generation time. |
| `rl.policy.load_model` | A training worker loading the policy; a root span, once per worker process | The controller builds the policy in its own process, inside `rl.startup` | It is a child of `rl.startup`, not a root. A query for root load spans per worker finds none; its time is also inside `rl.startup`. |
| `rl.startup` | Everything the launcher does before training begins | Also covers restoring the checkpoint on resume, which has no span of its own | On a resumed run, startup is longer by the restore, and the two cannot be separated. |

#### 3. Not instrumented, or cannot be

| Unit of work / span | Status | Reason | What would make it possible |
|---|---|---|---|
| rl.checkpoint.load (the policy checkpoint, `restore`) | no registered name | The two registered load spans cover only the experience queue | A registry name for loading the policy checkpoint |
| Scoring the answers (`compute_rewards`) | no registered name | In the registry's producer the environment scores during the rollout; this loop scores after generation, inside the step. Its time is in the step and in no bucket. | A registry name for the scoring pass, or scoring inside the rollout span |
| `rl.vllm.load_model` | not applicable | Generation runs in the training process | — |
| `rl.sc.policy_and_reference_logprobs`, `rl.sc.logprob_inference_prep` | not applicable | No reference model and no separate log-probability pass | — |
| `rl.gym.run_rollouts` | not applicable | Rollouts are generated in process, not by NeMo-Gym | — |
| `rl.data_plane.put`, `.get`, `.capture_checkpoint`, `.save_checkpoint`, `.load_checkpoint`, `.restore_shards` | not applicable | No experience queue | — |
| `rl.weight_sync` | not applicable | One process holds the only copy of the weights | — |
| `rl.sc.rollout_checkpoint.save` | not applicable | No rollout state to snapshot | — |
| `rl.checkpoint.finalize` | not applicable | The save is synchronous and durable when it returns | — |
| `rl.idle.buffer_starvation`, `rl.idle.refit_bubble` | not applicable | The step generates its own rollouts and never waits | — |

#### 4. Changes to your code

| File:line | Change | For which span | How the unchanged behaviour was checked |
|---|---|---|---|
| `train.py`, `Policy.update` | Split into `Policy.gradients` (forward and backward) and `Policy.apply` (the update); the loop calls them in the same order | `rl.sc.policy_training` and `rl.sc.policy_optimizer_step` as two sibling leaves | Same printed losses and a byte-identical checkpoint after 20 steps with the same seed |
| `train.py`, `validate` | Takes the step as a third argument | `rl.grpo.evaluate` and the reward span inside it carry `rl.iteration` | Same validation rewards printed |

#### Verification

| Check | Result |
|---|---|
| Audit after the edits | 12 instrumented, 0 missing, 1 no registered name, 15 not applicable |
| Shim loads without Lens | PASS |
| Run with telemetry off | unchanged |
| validate_spans.py | 5 PASS |
| Meaning checklist | 12 spans checked, 4 differences |

The run emits 24 `rl.grpo.reward_calculation` spans for 20 steps: 4 are inside the
validation passes, where they carry `rl.bucket=overhead`.

#### To enable

`TOYRL_OTEL_ENABLED=1`, and `TOYRL_OTEL_SPAN_GROUPS=per_step` for the step and its
phases (`profiling` adds the per-prompt-group rollout span).
