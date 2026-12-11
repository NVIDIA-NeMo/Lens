# `model/` — the semantic-convention registry (source of truth for attribute, span and event names)

This directory **is** the definition of every attribute, span and event name Lens
exposes. One YAML record per name; the Python constants in `../attributes.py`,
`../spans.py` and `../events.py` are **generated from here** by
[weaver](https://github.com/open-telemetry/weaver). Editing a name
is a reviewable diff against the registry, not an untracked edit to a Python
module nobody reviews.

The registry uses the OTel semconv shape: each file is one `attribute_group`
(`id: registry.<ns>`) whose `attributes:` list carries the names. Each attribute
pins the Python constant it generates via `annotations.constant`, so the emitted
name is exact (e.g. `gen_ai.operation.name` → `GENAI_OPERATION_NAME`, which a
mechanical `screaming_snake_case` would get wrong).

Span and event names live in the `*_spans.yaml` files (`nv_dl_spans.yaml`,
`rl_spans.yaml`, `gym_spans.yaml`) as `type: span` / `type: event`
groups (`id: span.<name>` / `id: event.<name>`), each with its own
`annotations.constant`. Their `attributes:` are `ref`s to attributes defined in
the attribute groups: a record lists the attributes this registry defines for that
span or event. Producers may set others the registry does not define (see
"Deliberately deferred" below).
A span charged to a goodput bucket also states it, as `annotations.bucket`
(`productive`, `overhead` or `idle`); a record has one exactly when it references
`rl.bucket`, and `tests/test_semconv_spans_events.py` holds the two together.
They generate into separate modules (`nemo.lens.semconv.spans`,
`nemo.lens.semconv.events`), not into the `nemo.lens.semconv` star-export.

## Where the names live now

```
model/*.yaml                     ← source of truth (this dir)
  │  weaver registry generate
  ▼
_generated/{attributes,spans,events}.py   ← GENERATED constants (do not edit)
  │  from ._generated.<kind> import *
  ▼
attributes.py                    ← thin shim: re-exports + owns SEMCONV_VERSION
spans.py, events.py              ← thin shims: re-export + ALL_SPANS / ALL_EVENTS
```

## The rules

1. **The model is the source of truth.** `../attributes.py` and
   `../_generated/attributes.py` are derived. Never hand-edit either.

2. **To add or change a name, edit the model and regenerate** (below), in the
   **same PR**. Two tests enforce this:
   - `tests/test_semconv_generated.py` regenerates and asserts the committed
     `_generated/attributes.py` is byte-identical (runs where weaver is present;
     `REQUIRE_WEAVER=1` makes a missing weaver a failure, not a skip).
   - `tests/test_semconv_model_parity.py` is weaver-independent and always runs:
     it asserts the model and the importable constants are the same name set.

3. **Renaming a name is not a local change.** `lens-monitor` classifies spans
   through a hand-written name → bucket map. A name missing from that map is
   silently skipped and its time lands in `unobserved`, charged as **BAD** — so a
   rename *lowers measured goodput with no error surfaced anywhere*. The map
   already carries `# old name` entries; this has happened before. A rename is a
   cross-repo change with an owner conversation.

4. **Namespace ownership** (who a change must go through):

   | Namespace(s) | Owner | Briefs |
   |---|---|---|
   | `nv.dl.*`, `nv.gpu.*`, `slurm.*`, `inverted.*` | Lens / NVIDIA | authored |
   | `nemo.*` other than `nemo.gym.*`, `wandb.*` | Lens-internal | `TODO` (intentional) |
   | `dl.*` | legacy, future undecided | `TODO` (intentional) |
   | `rl.*` span names and the goodput attributes they carry (`rl_spans.yaml`, `rl.yaml`) | **NeMo-RL** — recorded here as emitted; a change goes through NeMo-RL. `rl.weight_sync` is the exception: reserved, emitted by no producer | authored from NeMo-RL's code and production traces, pending owner review |
   | `gym.*` span names and the `nemo.gym.*` attributes they carry (`gym_spans.yaml`, `nemo_gym.yaml`) | **NeMo-Gym** — recorded here as emitted; a change goes through NeMo-Gym | authored from NeMo-Gym's code and production traces, pending owner review |
   | the other `rl.*`, `gym.*` attributes | **NeMo-RL** — RL *metrics* are declared in that tree, not here | `TODO` (intentional) |
   | `gen_ai.*`, `k8s.*`, `host.*` | **upstream OTel** | pointer brief only |

5. **`stability: development` on every record means no compatibility promise
   yet.** Names may still change while the spelling conflicts (below) are settled.

## Regenerating

Weaver is a Rust binary, pinned to the version the CI job installs:

```bash
# install weaver (macOS arm64 shown; see the OTel weaver releases for other OSes)
curl -sL https://github.com/open-telemetry/weaver/releases/download/v0.25.1/weaver-aarch64-apple-darwin.tar.xz \
  | tar xJ --strip-components=1 -C "$HOME/.local/weaver"

# regenerate after ANY model edit, then commit the result
weaver registry generate -r src/nemo/lens/semconv/model -t templates python /tmp/gen
cp /tmp/gen/*.py src/nemo/lens/semconv/_generated/
```

The templates are `templates/registry/python/{attributes,spans,events}.py.j2`
(+ `weaver.yaml`).

## Inventory

Thirteen namespaces, **174 records** across 13 files (+ `manifest.yaml`, which carries
the registry `schema_url` and version), plus **74 spans and 2 events**: 26 spans
and the 2 events in `nv_dl_spans.yaml`, 36 spans in `rl_spans.yaml` and 12 in
`gym_spans.yaml`.

- **Spans and events (`nv_dl_spans.yaml`)** are spelled as producers emit them
  today (Megatron and the launch scripts), verified against production traces.

- **RL and SFT spans (`rl_spans.yaml`)** are the NeMo-RL spans that bound a unit
  of work every post-training framework has: a run, a step, the policy update, a
  rollout, a hand-off of experience, a checkpoint, a validation pass, a wait.
  NeMo-RL emits more; spans for its own implementation (setup phases,
  transfer-queue housekeeping, loader construction) are left to NeMo-RL. Of the 36,
  31 are single-controller and SFT v2 names seen in production; four
  (`rl.grpo.reward_calculation`, `rl.ppo.reward_calculation`, `rl.grpo.evaluate`,
  `rl.ppo.evaluate`) are emitted by NeMo-RL's GRPO and PPO loops and were not seen
  in production; and `rl.weight_sync` is reserved, emitted by no producer. Each
  note says which. Leaf spans reference `rl.bucket` and state the bucket in
  `annotations.bucket` (21 records); umbrella spans do neither, and that absence
  is what keeps a goodput rollup from counting time twice within one process.
  Workers emit bucketed leaves too, at the same time as the controller, so a
  rollup sums per process (see the `rl.bucket` note in `rl.yaml`).
  `lens-monitor-post-training` scores goodput from these names and attributes.

- **Gym spans (`gym_spans.yaml`)** are the NeMo-Gym spans that bound a unit of
  work every environment has: a run, coming up, an episode, preparing and
  releasing the environment, a model call, an environment step, scoring, a
  checkpoint. NeMo-Gym emits more; the stages inside startup, the agent's span,
  sandbox file transfer and resource readings, and the other
  checkpoint-coordination operations are left to NeMo-Gym. Of the 12, 11 were seen
  in production and `gym.job` was not. None carries `rl.bucket`. Each references
  the `nemo.gym.*` attributes it carries, which `nemo_gym.yaml` defines: 40 names
  that NeMo-Gym's provider-independent code sets under a fixed key, 15 of them
  carried only by spans this registry leaves out. The spans carry more than that.
  Left out are the keys a sandbox provider sets on its own (`nemo.gym.sandbox.sample.*`,
  `nemo.gym.sandbox.submitted.*`), the keys with an index in them
  (`nemo.gym.sandbox.allocation.component.<n>.*`) and `process.pid`. The HTTP spans
  of a Gym process are named by the upstream OTel instrumentors and are not
  recorded.

- **Authored (`nv.dl.*`, `nv.gpu.*`, `slurm.*`, `inverted.*`):** no `TODO` remains.
- **Upstream (`gen_ai.*`, `k8s.*`, `host.*`):** standard OTel names, not Lens
  semantics. Their brief is a pointer to upstream (not a local description that
  could drift); they track OTel semconv **v1.29.0** (`SEMCONV_VERSION`).
- **`TODO` on purpose (`dl.*`, `rl.*`, `gym.*`, `nemo.*`, `wandb.*` — 29
  records):** the correct outcome, not unfinished. `dl.*` is legacy; `rl.*`/`gym.*`
  are NeMo-RL's; `nemo.*`/`wandb.*` are Lens-internal. **Do not guess a brief** —
  blank signals they need an owner decision. These still carry a placeholder
  `type: string`; settle the type when the brief is written. The six `rl.*`
  goodput attributes (`rl.bucket`, `rl.efficiency.category`, `rl.iteration`,
  `rl.weight_version`, `rl.rollout.attempt`, `rl.target_step`) and the 40
  `nemo.gym.*` attributes are not in this count: they are typed and authored.

## Notes for the next reader

- **`inverted.*` (4 records)** were added by `fix: preserve explicit spans across
  clock inversions (#75)`. Their `*_seconds` values are string-encoded on the wire
  (`span_utilities.py`), so they are `type: string`; `inverted.skew` is `boolean`.
- **Three `slurm.*` names are RETIRED** — `slurm.cluster`, `slurm.nodelist`,
  `slurm.torchelastic.restart_count` are kept as constants (in
  `SLURM_RETIRED_RESOURCE_ATTRIBUTE_KEYS`, `../resources.py`) but no longer emitted.
  Use `slurm.cluster.name`, not `slurm.cluster`.

## Deliberately deferred

- **Spelling conflicts.** Lens spells some names one way, the standalone registry
  or Megatron another: `micro_batch_size` vs `microbatch_size`, `train_iters` vs
  `train_iterations`, `nv.dl.training.iter_block` vs `loop_pass`, the
  `nv.dl.training.evaluate.step` span and `evaluate.iteration` attribute (swapped in
  the standalone registry), `nv.dl.training.evaluate.iteration_count` vs
  `evaluate.step_count`, and `nv.nvrx.ckpt.*` vs `nv.nvrx.checkpoint.*`. The
  registry records **Lens's current spelling**; choosing the winner is an owner
  conversation held against these files. Resolving one is a rename — see rule 3.
- **Requirement levels.** For records both registries define, Lens sets a level
  from what producers emit, so four differ from the standalone registry:
  `iteration.skipped` on `iteration` and `optimizer.update_successful` on
  `optimizer_step` (required here, recommended there), and
  `measurement.domain` and `loss_scale` on the `numerics` event (recommended here,
  required and conditionally required there).
- **Attributes producers set that this registry does not define.** Megatron sets
  `num_microbatches`, with no namespace, on `nv.dl.training.iteration.forward_backward`,
  pending a namespaced name; and `nv.mcore.model.config.model_type` on
  `nv.dl.training.startup`, which belongs to the `nv.mcore.*` namespace.
- **Framework-specific span names under `nv.dl.*`.** Megatron emits three startup
  phases of its own as `nv.dl.training.startup.initialize_megatron`,
  `.jit_fusion_options` and `.weight_hash_check`. They are not registered here:
  they belong under `nv.mlm.*`, and moving them is Megatron's change.
- **GPU sniff-test spans and event.** Megatron emits
  `nv.dl.resiliency.gpu_sniff.startup`, `.periodic` and the
  `nv.dl.resiliency.gpu_sniff.measurement` event, but no other framework has a
  sniff test, so they are not registered here, and neither are the event's
  workload-shape attributes. Lens keeps the four `gpu_sniff.*` attributes from #85.
