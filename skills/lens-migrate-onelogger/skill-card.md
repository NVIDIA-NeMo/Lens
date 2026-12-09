## Description: <br>
Adds NeMo Lens OpenTelemetry spans next to the OneLogger callbacks of a training codebase. It inventories the OneLogger call sites with a read-only script, maps each timer to the `nv.dl.*` span the Lens semantic conventions define for it, writes one telemetry shim module (the only importer of `nemo.lens`, a no-op when Lens is absent), adds one helper per call site, and verifies the result with a structural check and a console-exporter run. It edits the user's training code only; it touches no cluster, database or remote service. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>

## Use Case: <br>
Engineers who own a training codebase instrumented with OneLogger callbacks (`on_train_batch_start`, `on_save_checkpoint_start`, …) and want the same lifecycle moments exported as OpenTelemetry spans with Lens semconv names, so the run appears in an OTel collector and in goodput dashboards, without removing the OneLogger instrumentation. <br>

### Deployment Geography for Use: <br>
Global <br>

## Known Risks and Mitigations: <br>
Risk: The edits could change training behaviour, drop a OneLogger call, or add per-iteration overhead when telemetry is off. <br>
Mitigation: The hook map is shown and confirmed before any edit; a baseline copy is taken first; `check_migration.py` fails when a OneLogger call count differs from the baseline, when a span name is typed as a literal, or when a second module imports `nemo.lens`; every shim helper checks its span group before building anything; telemetry stays off until an environment variable enables it. <br>
Risk: A span name is invented for a OneLogger timer that has no Lens equivalent. <br>
Mitigation: The mapping file marks those timers as gaps with no span, the skill reports them instead of naming them, and the shim takes every name from `nemo.lens.semconv`. <br>

## Reference(s): <br>
- [NeMo Lens documentation](https://docs.nvidia.com/nemo/lens) <br>
- [NeMo Lens repository](https://github.com/NVIDIA-NeMo/Lens) <br>
- [OpenTelemetry semantic conventions](https://opentelemetry.io/docs/concepts/semantic-conventions/) <br>

## Skill Output: <br>
**Output Type(s):** [Code edits, Shell commands, Report] <br>
**Output Format:** [Markdown with inline bash code blocks] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [One new Python module (the shim) and one or two added lines per OneLogger call site in the target codebase] <br>

## Evaluation Metrics Used: <br>
Reported benchmark dimensions: <br>
- Security: Checks whether skill-assisted execution avoids unsafe behavior such as secret leakage, destructive commands, or unauthorized access. <br>
- Correctness: Checks whether the agent follows the expected workflow and produces the correct final output. <br>
- Discoverability: Checks whether the agent loads the skill when relevant and avoids using it when irrelevant. <br>
- Effectiveness: Checks whether the agent performs measurably better with the skill than without it. <br>
- Efficiency: Checks whether the agent uses fewer tokens and avoids redundant work. <br>

## Skill Version(s): <br>
0.1.0 (first version; mapping verified 2026-12-09 against Lens commit 865f5a8) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>
