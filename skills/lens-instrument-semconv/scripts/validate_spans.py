#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare the spans a run emitted with what the registry says about them.

Usage:
    python3 validate_spans.py --profile <PROFILE> --log <LOG_PATH> [--namespace <NAMESPACE>]
        [--format md|json]

``<LOG_PATH>`` is the output of a run with the console exporter
(``<ENV_PREFIX>_EXPORTER=console``): the JSON objects the OpenTelemetry SDK prints, with
any other text between them. Read-only. One line per check, ``PASS`` or ``DIFF``, and
under a ``DIFF`` one line per span name that differs:

- ``names``                every span and event name is in the registry, or is a private
  ``nv.<NAMESPACE>.*`` name.
- ``required-attributes``  every span carries the attributes the registry marks required.
- ``bucket``               a span the registry gives a bucket carries that value in
  ``rl.bucket``; a span the registry gives none carries no ``rl.bucket``. Inside a span
  that reclassifies what it wraps, the reclassified value is the expected one.
- ``bucket-nesting``       no span that carries ``rl.bucket`` is an ancestor, in the same
  process, of another one that does: a rollup would count that time twice.
- ``parents``              a span whose profile row names a parent has that span among
  its ancestors. A span inside a reclassifying span (a validation pass) is exempt.

Then two ``INFO`` blocks: how many spans of each name the run emitted, beside the count
of the profile's step span, and the profile spans the run did not emit. Every ``DIFF``
line is either fixed or copied into the report's "Differences from the semconv" table.
A span that was not emitted is not proof that it is not instrumented: the run may not
have reached that code.

Exit status: 0 no difference, 1 at least one ``DIFF``, 2 bad arguments, 3 the log holds
no spans.
Standard library only; Python 3.9 or newer.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from semconv_lib import emitted_names, load_catalog, load_profiles  # noqa: E402

BUCKET = "rl.bucket"


def read_spans(text: str) -> list[dict]:
    """The span objects in console-exporter output, skipping everything else."""
    decoder = json.JSONDecoder()
    spans = []
    index = 0
    while True:
        index = text.find("{", index)
        if index < 0:
            break
        try:
            value, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            index += 1
            continue
        index = end
        if isinstance(value, dict) and "name" in value and isinstance(value.get("context"), dict):
            spans.append(value)
    return spans


def _process(span: dict) -> str:
    resource = span.get("resource") or {}
    return json.dumps(resource.get("attributes", {}), sort_keys=True)


def validate(spans: list[dict], profile: str, namespace: str | None) -> dict:
    """The checks for ``spans`` against ``profile``."""
    catalog = load_catalog()
    registered = emitted_names(catalog)
    spec = load_profiles()["profiles"][profile]
    units = [u for u in spec["units"] if u["span"]]
    reclassify = {u["span"]: u["reclassifies"] for u in units if u.get("reclassifies")}
    private = f"nv.{namespace}." if namespace else None

    by_id = {s["context"].get("span_id"): s for s in spans}
    counts = Counter(s["name"] for s in spans)

    def ancestors(span: dict):
        seen = set()
        current = span
        while True:
            parent_id = current.get("parent_id")
            if not parent_id or parent_id in seen:
                return
            seen.add(parent_id)
            current = by_id.get(parent_id)
            if current is None:
                yield None  # the parent is not in this log (another process, or dropped)
                return
            yield current

    checks: list[dict] = []

    def check(name: str, problems: dict[str, str], ok: str) -> None:
        lines = [f"{key}: {text}" for key, text in sorted(problems.items())]
        checks.append(
            {"check": name, "result": "DIFF" if lines else "PASS", "lines": lines or [ok]}
        )

    # names
    problems: dict[str, str] = {}
    event_counts: Counter = Counter()
    for span in spans:
        for event in span.get("events") or []:
            event_counts[event.get("name")] += 1
    for name, count in sorted({**counts, **event_counts}.items()):
        if name in registered or (private and name.startswith(private)):
            continue
        problems[name] = f"{count} emitted; not in the registry" + (
            f" and not a private {private}* name" if private else ""
        )
    check("names", problems, f"{len(spans)} spans, {len(counts)} names, all registered or private")

    # required-attributes
    problems = {}
    lacking: dict[tuple[str, str], int] = defaultdict(int)
    for span in spans:
        record = registered.get(span["name"])
        if record:
            attributes = span.get("attributes") or {}
            for ref in record["attributes"]:
                if ref["requirement"] == "required" and ref["name"] not in attributes:
                    lacking[(span["name"], ref["name"])] += 1
        for event in span.get("events") or []:
            record = registered.get(event.get("name"))
            if record:
                attributes = event.get("attributes") or {}
                for ref in record["attributes"]:
                    if ref["requirement"] == "required" and ref["name"] not in attributes:
                        lacking[(event["name"], ref["name"])] += 1
    for (name, attribute), count in lacking.items():
        total = counts.get(name) or event_counts.get(name)
        text = f"{count} of {total} lack required `{attribute}`"
        problems[name] = f"{problems[name]}; {text}" if name in problems else text
    check("required-attributes", problems, "every required attribute is present")

    # bucket
    problems = {}
    wrong: dict[tuple[str, str], int] = defaultdict(int)
    for span in spans:
        record = registered.get(span["name"])
        if not record:
            continue
        attributes = span.get("attributes") or {}
        actual = attributes.get(BUCKET)
        expected = record.get("bucket")
        refs = {a["name"]: a["requirement"] for a in record["attributes"]}
        if expected:
            for ancestor in ancestors(span):
                if ancestor and ancestor["name"] in reclassify:
                    expected = reclassify[ancestor["name"]]
                    break
            if actual is None and refs.get(BUCKET) != "required":
                continue  # the registry lets this span be an umbrella
            if actual != expected:
                wrong[
                    (span["name"], f"carries rl.bucket={actual!r}, registry says {expected!r}")
                ] += 1
        elif actual is not None:
            wrong[(span["name"], f"carries rl.bucket={actual!r}, registry gives it no bucket")] += 1
    for (name, text), count in wrong.items():
        line = f"{count} of {counts[name]} {text}"
        problems[name] = f"{problems[name]}; {line}" if name in problems else line
    check("bucket", problems, "every rl.bucket value matches the registry")

    # bucket-nesting
    problems = {}
    nested: dict[tuple[str, str], int] = defaultdict(int)
    for span in spans:
        if BUCKET not in (span.get("attributes") or {}):
            continue
        for ancestor in ancestors(span):
            if ancestor is None:
                break
            if BUCKET in (ancestor.get("attributes") or {}) and _process(ancestor) == _process(
                span
            ):
                nested[(span["name"], ancestor["name"])] += 1
                break
    for (name, outer), count in nested.items():
        line = f"{count} of {counts[name]} sit inside bucketed `{outer}` in the same process"
        problems[name] = f"{problems[name]}; {line}" if name in problems else line
    check("bucket-nesting", problems, "no bucketed span wraps another in one process")

    # parents
    problems = {}
    unknown: Counter = Counter()
    for unit in units:
        parent = unit.get("parent")
        if not parent or unit["shape"] == "event" or not counts.get(unit["span"]):
            continue
        if not counts.get(parent):
            continue
        orphans = 0
        for span in spans:
            if span["name"] != unit["span"]:
                continue
            chain = list(ancestors(span))
            if any(a and a["name"] == parent for a in chain):
                continue
            if any(a and a["name"] in reclassify for a in chain):
                continue  # inside a validation pass, which has no step above it
            if chain and chain[-1] is None:
                unknown[unit["span"]] += 1
            else:
                orphans += 1
        if orphans:
            problems[unit["span"]] = (
                f"{orphans} of {counts[unit['span']]} have no `{parent}` ancestor"
            )
    check("parents", problems, "every span sits under the parent its profile row names")

    step_span = spec["step_span"]
    profile_names = []
    for unit in units:
        if unit["span"] not in profile_names:
            profile_names.append(unit["span"])
    count_rows = [
        {"name": n, "count": counts.get(n) or event_counts.get(n, 0)}
        for n in profile_names
        if counts.get(n) or event_counts.get(n)
    ]
    count_rows += [
        {"name": n, "count": c} for n, c in sorted(counts.items()) if n not in profile_names
    ]
    not_emitted = [
        {"name": u["span"], "expect": u["expect"], "where": u["where"]}
        for u in units
        if not (counts.get(u["span"]) or event_counts.get(u["span"]))
    ]
    seen = set()
    not_emitted = [r for r in not_emitted if not (r["name"] in seen or seen.add(r["name"]))]
    return {
        "profile": profile,
        "spans": len(spans),
        "checks": checks,
        "step_span": step_span,
        "step_count": counts.get(step_span, 0),
        "counts": count_rows,
        "not_emitted": not_emitted,
        "parents_not_in_log": dict(unknown),
    }


def render(result: dict) -> str:
    lines = [f"profile: {result['profile']}   spans in the log: {result['spans']}", ""]
    for item in result["checks"]:
        if item["result"] == "PASS":
            lines.append(f"PASS {item['check']:<20} {item['lines'][0]}")
        else:
            lines.append(f"DIFF {item['check']}")
            lines += [f"     {line}" for line in item["lines"]]
    lines += ["", f"INFO counts (step span `{result['step_span']}`: {result['step_count']})"]
    lines += [f"     {row['count']:>6}  {row['name']}" for row in result["counts"]]
    lines += ["", "INFO not emitted in this run"]
    if result["not_emitted"]:
        lines += [
            f"     {row['name']}  ({row['expect']}; emitted by: {row['where']})"
            for row in result["not_emitted"]
        ]
    else:
        lines.append("     none")
    if result["parents_not_in_log"]:
        lines += ["", "INFO parent not in this log (another process, or not exported)"]
        lines += [f"     {n}: {c}" for n, c in sorted(result["parents_not_in_log"].items())]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    profiles = load_profiles()["profiles"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", required=True, choices=sorted(profiles))
    parser.add_argument("--log", required=True, type=Path, help="console-exporter output")
    parser.add_argument("--namespace", help="the shim's NAMESPACE; allows nv.<NAMESPACE>.* names")
    parser.add_argument("--format", choices=["md", "json"], default="md")
    args = parser.parse_args(argv)
    if not args.log.is_file():
        print(f"error: {args.log} is not a file", file=sys.stderr)
        return 2
    spans = read_spans(args.log.read_text(encoding="utf-8", errors="replace"))
    if not spans:
        print(
            f"error: no spans in {args.log}. Run with <ENV_PREFIX>_ENABLED=1 and "
            "<ENV_PREFIX>_EXPORTER=console, and shut telemetry down so the spans are flushed.",
            file=sys.stderr,
        )
        return 3
    result = validate(spans, args.profile, args.namespace)
    if args.format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(render(result), end="")
    return 1 if any(c["result"] == "DIFF" for c in result["checks"]) else 0


if __name__ == "__main__":
    sys.exit(main())
