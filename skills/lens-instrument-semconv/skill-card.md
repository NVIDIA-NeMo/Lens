## Description: <br>
Brings a training or rollout codebase in line with the NeMo Lens semantic conventions. It classifies the workload (pre-training, or post-training SFT, GRPO, PPO or Gym) with a read-only script, audits which registered spans the code emits and which it lacks, adds the missing spans through one telemetry shim whose helpers take every name, required attribute and goodput bucket from the registry, and then validates that each span bounds what the registry says, reporting every difference, every span that is not or cannot be emitted, and every change made to the user's code. It edits the user's training code only; it touches no cluster, database or remote service. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>

## Use Case: <br>
Engineers who own a training framework and want its telemetry to carry the span names, attributes and goodput buckets the Lens semantic conventions register, so that dashboards and lens-monitor read the run correctly, and who need to know exactly where their instrumentation differs from the registry's descriptions. <br>

### Deployment Geography for Use: <br>
Global <br>

## Known Risks and Mitigations: <br>
Risk: The edits, including the code changes a span may need, could change training behaviour or add per-step overhead when telemetry is off. <br>
Mitigation: The audit table, the plan and each code change are shown and confirmed before any edit; a baseline copy is taken first; only behaviour-preserving changes are allowed and each is listed in the report; every helper checks its span group before building anything; the run is repeated with telemetry off and compared. <br>
Risk: A span is emitted under the right name and bounds different work, so data is read with the wrong meaning. <br>
Mitigation: `validate_spans.py` checks names, required attributes, buckets, nesting and parents on a real run, a twelve-question checklist compares each span with the registry text, and every difference is reported with its effect on the data. <br>
Risk: A span name is invented, or an existing one renamed, which silently changes measured goodput. <br>
Mitigation: The profiles hold registry names only and tests enforce it; a unit with no fitting name is reported as a gap; existing names are never renamed. <br>

## Reference(s): <br>
- [NeMo Lens documentation](https://docs.nvidia.com/nemo/lens) <br>
- [NeMo Lens repository](https://github.com/NVIDIA-NeMo/Lens) <br>
- [OpenTelemetry semantic conventions](https://opentelemetry.io/docs/concepts/semantic-conventions/) <br>

## Skill Output: <br>
**Output Type(s):** [Code edits, Shell commands, Report] <br>
**Output Format:** [Markdown with inline bash code blocks] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [A generated region of helpers in the telemetry shim, one added line per span in the target codebase, behaviour-preserving code changes where a span needs them, and a four-table report] <br>

## Evaluation Metrics Used: <br>
Reported benchmark dimensions: <br>
- Security: Checks whether skill-assisted execution avoids unsafe behavior such as secret leakage, destructive commands, or unauthorized access. <br>
- Correctness: Checks whether the agent follows the expected workflow and produces the correct final output. <br>
- Discoverability: Checks whether the agent loads the skill when relevant and avoids using it when irrelevant. <br>
- Effectiveness: Checks whether the agent performs measurably better with the skill than without it. <br>
- Efficiency: Checks whether the agent uses fewer tokens and avoids redundant work. <br>

## Skill Version(s): <br>
0.1.0 (first version; profiles verified 2026-12-15 against the Lens registry at commit 063bd47) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>
