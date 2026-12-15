# Does the span mean what the registry says?

Answer every question for every span the code emits, old and new. The text to compare
against is what `describe_span.py --profile <PROFILE> <SPAN_NAME>` prints: `brief`,
`note`, `bucket`, `attribute`, and the profile's `occurs`, `parent` and `narrower`
lines. A "no" is one row of the report's "Differences from the semconv" table. Do not
leave a difference out for being small.

| # | Question | How to check | Typical difference |
|---|---|---|---|
| 1 | Does the span **start** where the registry says the unit starts? | Read the first statement inside the `with` (or the `begin`) against `brief` and `note` | The data fetch sits inside an iteration span whose text excludes it, or outside one whose text includes it |
| 2 | Does it **end** where the registry says? | Read the last statement inside the `with` (or the `end`) | A span that should end when the checkpoint is durable ends when the save call returns |
| 3 | Does it **contain only** that unit? | List every call inside the block | Logging, metric reporting or a device sync inside a `productive` leaf |
| 4 | Does it contain **all** of that unit? | Search for the same work done outside the block (a second code path, a retry loop, a fallback) | One of two call sites is wrapped; an early `continue` skips the span |
| 5 | Is it emitted **once per** what the registry says (run, process, step, checkpoint)? | The `INFO counts` block of `validate_spans.py` against the step count | One span per epoch where the text says one per step; one per micro-batch where it says one per iteration |
| 6 | Is it emitted by the **process** the registry names? | Where the helper is called: launcher, controller, worker | A model-load span opened in the controller where the text says each worker emits its own |
| 7 | Does it have the **parent** the registry describes, and is it a root where the text says it is? | The `parents` check; the profile's `parent` line; phrases such as "root span", "a trace of its own" | A startup span that stays open into training, so the job joins its trace |
| 8 | Is its **bucket** the registry's, and is an umbrella left without one? | The `bucket` and `bucket-nesting` checks; the `bucket` line | Generation inside a step is covered only by an umbrella, so that time is in no bucket |
| 9 | Does each **attribute** hold what its brief says, in the unit it says? | Read the argument passed for each attribute against its `attribute` line | An epoch index passed as `rl.iteration`; a step counted from 0 where the text says from 1 |
| 10 | Is the **status** meaningful as the registry describes it? | What makes the block raise | A verification that scores an answer as wrong raises inside `gym.verify`, whose text says that ends normally |
| 11 | Is the name **narrower** than the unit? | The `narrower` line | `rl.sc.*` emitted by a framework that is not NeMo-RL's single controller |
| 12 | Is the same work emitted **twice**, under two names or in two spans? | The audit's "not in the registry" table next to the checklist | An old unregistered span and a new registered one around the same block |

For every row of the Differences table, write the effect as a reader of the data would
meet it: which number is larger or smaller than the registry's meaning, by what, and in
which dashboard or rollup it shows. "Slightly different" is not an effect.

When the run could not be made (Step 7 not run), questions 5, 7 and 8 are answered from
the code alone: mark those answers `static only`.
