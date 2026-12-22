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

"""List which spans of a workload profile a codebase emits, and which it does not.

Usage:
    python3 audit_spans.py <TARGET_PATH> --profile <PROFILE> [--shim <SHIM_PATH>]...
        [--not-applicable <SPAN_OR_UNIT>=<REASON>]... [--missing <SPAN>=<REASON>]...
        [--instrumented <SPAN>=<REASON>]... [--format md|json]

Read-only. For every unit of work of ``<PROFILE>`` (``references/workload_profiles.json``)
it looks for the registered span name in ``<TARGET_PATH>`` and prints one row:

- ``instrumented``  the name is emitted. Evidence is one of: ``constant`` (a
  ``nemo.lens.semconv`` constant), ``literal`` (the name typed as a string),
  ``template`` (an f-string or ``%``/``.format`` template that can produce the name:
  open the line and confirm it does), ``helper call`` (a call of a ``--shim`` helper
  that emits it).
- ``instrumented under an unregistered name``  the unit is emitted under a name the
  registry does not hold, which differs from the registered one only in its second
  segment (``rl.grpo.step`` for ``rl.sc.step``).
- ``missing``  nothing emits it. A helper that exists in a ``--shim`` module and is
  never called counts as missing, and the row says so.
- ``no registered name``  the profile has no name for the unit; it cannot be emitted
  under a registry name.
- ``not applicable``  only through ``--not-applicable``, with the reason shown.

``--shim`` names a module that holds span helpers (the stage-one telemetry shim, or the
framework's own telemetry module). Names inside it count where its helpers are called,
not where they are defined. A shim rendered by ``lens-migrate-onelogger`` is recognised
without ``--shim`` and a note says so; any other helper module must be named, or every
span it defines a helper for reads as ``instrumented``. ``--missing`` overrides a ``template`` row whose template
cannot produce the name; ``--instrumented`` overrides a ``missing`` row whose name is
built at run time in a way the scan cannot follow. Both show the reason in the row. A second table lists every span name the code emits that the
registry does not hold, and a last line names every module outside the ``--shim``
modules that imports ``nemo.lens`` or ``opentelemetry``.

Exit status: 0 the audit ran, 2 bad arguments.
Standard library only; Python 3.9 or newer.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from semconv_lib import (  # noqa: E402
    NAME_RE,
    constants,
    emitted_names,
    load_catalog,
    load_profiles,
    python_files,
    relative,
    shell_files,
    stale_note,
    variant_key,
)

SPAN_CALLEE = re.compile(r"span|trace_fn", re.IGNORECASE)
SPAN_TARGET = re.compile(r"span", re.IGNORECASE)
SHELL_NAME = re.compile(r"(?<![A-Za-z0-9_.])((?:nv|rl|gym)\.[a-z0-9_]+(?:\.[a-z0-9_]+)+)")
FORMAT_FIELD = re.compile(r"\{[^{}]*\}|%[sdr]")
WILD = "[a-z0-9_]+"  # one segment: `rl.{algorithm}.evaluate`, `rl.data_plane.{op}`
WILD_ANY = "[a-z0-9_.]+"
MAX_SITES = 3
# Module-level names every shim rendered by lens-migrate-onelogger defines.
RENDERED_SHIM_NAMES = frozenset({"NAMESPACE", "ENV_PREFIX", "is_enabled", "setup", "shutdown"})


def _callee(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)


class _Module:
    """One parsed file with parent links."""

    def __init__(self, path: Path, rel: str) -> None:
        self.path = path
        self.rel = rel
        self.tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), str(path))
        self.parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(self.tree):
            for child in ast.iter_child_nodes(parent):
                self.parents[child] = parent

    def imports_telemetry(self) -> bool:
        for node in ast.walk(self.tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            if any(
                n == "opentelemetry" or n.startswith(("opentelemetry.", "nemo.lens")) for n in names
            ):
                return True
        return False

    def is_rendered_shim(self) -> bool:
        """Whether this is a telemetry shim rendered by the ``lens-migrate-onelogger`` skill."""
        names: set[str] = set()
        for node in self.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        return names >= RENDERED_SHIM_NAMES

    def outer_function(self, node: ast.AST) -> str | None:
        """The module-level function ``node`` sits in, if any."""
        found = None
        while node in self.parents:
            node = self.parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found = node.name
        return found

    def in_span_context(self, node: ast.AST) -> bool:
        """Whether a string is used as a span name: an argument of a span call, or a
        value bound to a name that says span."""
        parent = self.parents.get(node)
        if isinstance(parent, ast.Call) and node in parent.args:
            return bool(SPAN_CALLEE.search(_callee(parent) or ""))
        if isinstance(parent, ast.keyword) and parent.arg in ("name", "span_name"):
            call = self.parents.get(parent)
            return bool(SPAN_CALLEE.search(_callee(call) or ""))
        if isinstance(parent, (ast.Assign, ast.AnnAssign)) and parent.value is node:
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            for target in targets:
                label = getattr(target, "id", None) or getattr(target, "attr", None) or ""
                if SPAN_TARGET.search(label):
                    return True
        return False


def _template(node: ast.AST) -> tuple[str, re.Pattern, bool] | None:
    """(display text, pattern, open) for an f-string, ``%`` or ``.format`` name template.

    ``open`` marks a template that fixes nothing but the namespace (``rl.{…}``). It can
    produce any name, so it is evidence for none: it is listed, and a missing row that
    it could produce points at it.
    """
    parts: list[str] | None = None
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            else:
                parts.append(None)
    else:
        text = None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            left = node.left
            if isinstance(left, ast.Constant) and isinstance(left.value, str):
                text = left.value
        elif _callee(node) == "format" and isinstance(node.func, ast.Attribute):
            base = node.func.value
            if isinstance(base, ast.Constant) and isinstance(base.value, str):
                text = base.value
        if text is not None and FORMAT_FIELD.search(text):
            parts = []
            cursor = 0
            for match in FORMAT_FIELD.finditer(text):
                parts.append(text[cursor : match.start()])
                parts.append(None)
                cursor = match.end()
            parts.append(text[cursor:])
    if not parts or not isinstance(parts[0], str) or all(p is not None for p in parts):
        return None
    if not parts[0].startswith(("nv.", "rl.", "gym.")):
        return None
    display = "".join("{…}" if p is None else p for p in parts)
    if not re.fullmatch(r"[a-z0-9_.]+", display.replace("{…}", "x")):
        return None
    fixed = [s for s in display.replace("{…}", "").split(".") if s]
    is_open = len(fixed) < 2
    wild = WILD_ANY if is_open else WILD
    pattern = "".join(wild if p is None else re.escape(p) for p in parts)
    return display, re.compile(pattern), is_open


def scan(target: Path, shims: list[Path]) -> dict:
    """Every place ``target`` names a span: registered ones by name, the rest listed."""
    catalog = load_catalog()
    registered = emitted_names(catalog)
    by_constant = constants(catalog)
    attribute_names = set(catalog["attributes"])
    shim_paths = {p.resolve() for p in shims}

    sites: dict[str, list[dict]] = defaultdict(list)
    unregistered: dict[str, list[dict]] = defaultdict(list)
    helper_names: dict[str, set[str]] = defaultdict(set)  # shim helper → names it emits
    open_templates: dict[str, list[dict]] = defaultdict(list)
    modules: list[tuple[_Module, bool]] = []
    skipped: list[str] = []
    importers: list[str] = []
    detected_shims: list[str] = []

    for path in python_files(target):
        try:
            module = _Module(path, relative(path, target))
        except SyntaxError:
            skipped.append(relative(path, target))
            continue
        in_shim = path.resolve() in shim_paths
        if not in_shim and module.is_rendered_shim():
            # Left as ordinary code, every helper definition would read as a call site.
            in_shim = True
            detected_shims.append(module.rel)
        modules.append((module, in_shim))
    for shim in shims:
        if shim.resolve() not in {m.path.resolve() for m, _ in modules}:
            modules.append((_Module(shim, shim.name), True))

    def record(module: _Module, in_shim: bool, node: ast.AST, name: str, evidence: str) -> None:
        if in_shim:
            helper = module.outer_function(node)
            if helper:
                helper_names[helper].add(name)
            return
        sites[name].append({"file": module.rel, "line": node.lineno, "evidence": evidence})

    for module, in_shim in modules:
        if not in_shim and module.imports_telemetry():
            importers.append(module.rel)
        for node in ast.walk(module.tree):
            if isinstance(node, ast.Attribute) and node.attr in by_constant:
                record(module, in_shim, node, by_constant[node.attr], "constant")
            elif isinstance(node, ast.Name) and node.id in by_constant:
                if isinstance(node.ctx, ast.Load):
                    record(module, in_shim, node, by_constant[node.id], "constant")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                if isinstance(module.parents.get(node), ast.JoinedStr):
                    continue
                if not NAME_RE.match(value) or value in attribute_names:
                    continue
                if value in registered:
                    record(module, in_shim, node, value, "literal")
                elif module.in_span_context(node) and not in_shim:
                    unregistered[value].append({"file": module.rel, "line": node.lineno})
            template = _template(node)
            if template:
                display, pattern, is_open = template
                matched = [name for name in registered if pattern.fullmatch(name)]
                if is_open:
                    if matched and not in_shim:
                        site = {"file": module.rel, "line": node.lineno, "template": display}
                        for name in matched:
                            open_templates[name].append(site)
                else:
                    for name in matched:
                        record(module, in_shim, node, name, f"template {display}")
                if not in_shim and (module.in_span_context(node) or matched):
                    unregistered[display].append({"file": module.rel, "line": node.lineno})

    for path in shell_files(target):
        rel = relative(path, target)
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            for match in SHELL_NAME.finditer(line):
                name = match.group(1)
                if name in registered:
                    sites[name].append({"file": rel, "line": number, "evidence": "literal"})
                elif "--span" in line[: match.start()] and name not in attribute_names:
                    unregistered[name].append({"file": rel, "line": number})

    helper_calls: dict[str, list[dict]] = defaultdict(list)
    for module, in_shim in modules:
        if in_shim or not helper_names:
            continue
        for node in ast.walk(module.tree):
            label = None
            if isinstance(node, ast.Attribute):
                label = node.attr
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                label = node.id
            if label in helper_names:
                helper_calls[label].append({"file": module.rel, "line": node.lineno})
    uncalled: dict[str, list[str]] = defaultdict(list)
    for helper, names in helper_names.items():
        for name in names:
            if helper_calls[helper]:
                for call in helper_calls[helper]:
                    sites[name].append(dict(call, evidence=f"helper call {helper}"))
            else:
                uncalled[name].append(helper)

    return {
        "catalog": catalog,
        "sites": {k: sorted(v, key=lambda s: (s["file"], s["line"])) for k, v in sites.items()},
        "unregistered": {k: v for k, v in sorted(unregistered.items())},
        "uncalled": dict(uncalled),
        "open_templates": dict(open_templates),
        "python_files": len(modules),
        "skipped": skipped,
        "importers": sorted(importers),
        "detected_shims": detected_shims,
    }


def audit(
    target: Path,
    profile: str,
    shims: list[Path],
    not_applicable: dict[str, str] | None = None,
    forced_missing: dict[str, str] | None = None,
    forced_instrumented: dict[str, str] | None = None,
) -> dict:
    """The rows of the audit table for ``profile``."""
    not_applicable = not_applicable or {}
    forced_missing = forced_missing or {}
    forced_instrumented = forced_instrumented or {}
    profiles = load_profiles()["profiles"]
    spec = profiles[profile]
    found = scan(target, shims)
    catalog = found["catalog"]
    registered = emitted_names(catalog)
    sites = found["sites"]
    by_variant: dict[str, list[str]] = defaultdict(list)
    for name in found["unregistered"]:
        key = variant_key(name.replace("{…}", "x"))
        if key:
            by_variant[key].append(name)
    profile_spans = {unit["span"] for unit in spec["units"] if unit["span"]}
    rows = []
    for unit in spec["units"]:
        span = unit["span"]
        key = span or unit["unit"]
        row = {
            "unit": unit["unit"],
            "span": span,
            "bucket": registered[span].get("bucket") if span else None,
            "expect": unit["expect"],
            "when": unit.get("when"),
            "helper": unit.get("helper"),
            "shape": unit["shape"],
            "where": unit["where"],
            "sites": [],
            "note": "",
        }
        if key in not_applicable or unit["unit"] in not_applicable:
            row["status"] = "not applicable"
            row["note"] = not_applicable.get(key) or not_applicable[unit["unit"]]
        elif span is None:
            row["status"] = "no registered name"
            row["note"] = unit["gap"]
        elif span in forced_missing:
            row["status"] = "missing"
            row["note"] = forced_missing[span]
        elif span in forced_instrumented:
            row["status"] = "instrumented"
            row["note"] = forced_instrumented[span]
        elif sites.get(span):
            row["status"] = "instrumented"
            row["sites"] = sites[span]
        else:
            key = variant_key(span)
            twins = by_variant.get(key, []) if key else []
            other = [
                n
                for n in sites
                if key
                and n not in profile_spans
                and n in catalog["spans"]
                and variant_key(n) == key
            ]
            if twins:
                row["status"] = "instrumented under an unregistered name"
                row["note"] = "emitted as " + ", ".join(f"`{t}`" for t in twins)
                row["sites"] = [
                    dict(site, evidence=f"literal {t}")
                    for t in twins
                    for site in found["unregistered"][t]
                ]
            else:
                row["status"] = "missing"
                if span in found["uncalled"]:
                    helpers = ", ".join(f"{h}()" for h in sorted(found["uncalled"][span]))
                    row["note"] = f"helper {helpers} is defined and never called"
                elif unit["shape"] == "external":
                    row["note"] = "emitted by the launch script, not by the Python package"
                extra_notes = []
                if other:
                    names = ", ".join(f"`{n}`" for n in sorted(other))
                    extra_notes.append(
                        f"the code emits {names}, another loop's registered name for this unit"
                    )
                for site in found["open_templates"].get(span, [])[:1]:
                    extra_notes.append(
                        f"the template `{site['template']}` at {site['file']}:{site['line']} "
                        "can produce any name: read it"
                    )
                row["note"] = "; ".join([n for n in [row["note"], *extra_notes] if n])
        rows.append(row)

    extra = []
    for name, where in found["unregistered"].items():
        parts = name.split(".")
        private = parts[0] == "nv" and len(parts) > 2 and parts[1] not in ("dl", "gpu")
        extra.append(
            {
                "name": name,
                "kind": "private" if private else "template" if "{…}" in name else "unregistered",
                "sites": where,
            }
        )
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row["status"]] += 1
    notes = []
    stale = stale_note(catalog)
    if stale:
        notes.append(stale)
    if found["detected_shims"]:
        notes.append(
            "read as a helper module without --shim, because it is a shim rendered by "
            "lens-migrate-onelogger: "
            + ", ".join(found["detected_shims"])
            + ". Its span names count where its helpers are called, not where they are defined."
        )
    elif not shims and found["importers"]:
        notes.append(
            "no --shim was given, and the telemetry importers listed above were read as "
            "ordinary code. If one of them only defines span helpers, rerun with --shim "
            "<that file>: otherwise every span it has a helper for reads as instrumented."
        )
    if found["skipped"]:
        notes.append(
            "not parsed, so not audited (newer syntax than this interpreter; rerun with the "
            "project's own python): " + ", ".join(found["skipped"])
        )
    return {
        "profile": profile,
        "title": spec["title"],
        "target": str(target),
        "shims": [str(s) for s in shims] + found["detected_shims"],
        "python_files": found["python_files"],
        "catalog_generated_on": catalog.get("generated_on"),
        "rows": rows,
        "summary": dict(counts),
        "not_in_registry": extra,
        "telemetry_importers": found["importers"],
        "notes": notes,
    }


def _where(sites: list[dict]) -> str:
    shown = [f"{s['file']}:{s['line']} ({s['evidence']})" for s in sites[:MAX_SITES]]
    if len(sites) > MAX_SITES:
        shown.append(f"+{len(sites) - MAX_SITES} more")
    return ", ".join(shown)


def render(result: dict) -> str:
    lines = [
        f"profile: {result['profile']} — {result['title']}",
        f"target: {result['target']}   python files: {result['python_files']}"
        f"   helper modules: {', '.join(result['shims']) or 'none'}",
        f"registry snapshot: {result['catalog_generated_on']}",
        "",
        "| Unit of work | Span (registered name) | Bucket | Expect | Status | Where |",
        "|---|---|---|---|---|---|",
    ]
    conditions: list[str] = []
    for row in result["rows"]:
        span = f"`{row['span']}`" if row["span"] else "(none registered)"
        if row["expect"] == "core":
            expect = "core"
        else:
            if row["when"] not in conditions:
                conditions.append(row["when"])
            expect = f"if ({conditions.index(row['when']) + 1})"
        where = _where(row["sites"])
        if row["note"]:
            where = f"{where}; {row['note']}" if where else row["note"]
        lines.append(
            f"| {row['unit']} | {span} | {row['bucket'] or '—'} | {expect} "
            f"| {row['status']} | {where or '—'} |"
        )
    order = [
        "instrumented",
        "instrumented under an unregistered name",
        "missing",
        "no registered name",
        "not applicable",
    ]
    summary = ", ".join(f"{name} {result['summary'].get(name, 0)}" for name in order)
    if conditions:
        lines += [
            "",
            "Expect: `core` is work every workload of this class does; `if (n)` only when:",
        ]
        lines += [f"  ({number}) {text}" for number, text in enumerate(conditions, 1)]
    lines += ["", f"summary: {summary}", ""]
    if result["not_in_registry"]:
        lines += [
            "Emitted and not in the registry:",
            "",
            "| Name | Kind | Where |",
            "|---|---|---|",
        ]
        for item in result["not_in_registry"]:
            where = ", ".join(f"{s['file']}:{s['line']}" for s in item["sites"][:MAX_SITES])
            if len(item["sites"]) > MAX_SITES:
                where += f", +{len(item['sites']) - MAX_SITES} more"
            lines.append(f"| `{item['name']}` | {item['kind']} | {where} |")
    else:
        lines.append("Emitted and not in the registry: none")
    lines += [
        "",
        "telemetry importers outside the helper modules: "
        + (", ".join(result["telemetry_importers"]) or "none"),
    ]
    for note in result["notes"]:
        lines += ["", f"note: {note}"]
    return "\n".join(lines) + "\n"


def _pairs(values: list[str], flag: str) -> dict[str, str]:
    out = {}
    for value in values:
        key, sep, reason = value.partition("=")
        if not sep or not key.strip() or not reason.strip():
            raise ValueError(f"{flag} takes <SPAN_OR_UNIT>=<REASON>, got {value!r}")
        out[key.strip()] = reason.strip()
    return out


def main(argv: list[str] | None = None) -> int:
    profiles = load_profiles()["profiles"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", type=Path, help="package or file to audit")
    parser.add_argument("--profile", required=True, choices=sorted(profiles))
    parser.add_argument("--shim", type=Path, action="append", default=[], help="helper module")
    parser.add_argument("--not-applicable", action="append", default=[], metavar="KEY=REASON")
    parser.add_argument("--missing", action="append", default=[], metavar="SPAN=REASON")
    parser.add_argument("--instrumented", action="append", default=[], metavar="SPAN=REASON")
    parser.add_argument("--format", choices=["md", "json"], default="md")
    args = parser.parse_args(argv)
    if not args.target.exists():
        print(f"error: {args.target} does not exist", file=sys.stderr)
        return 2
    for shim in args.shim:
        if not shim.is_file():
            print(f"error: --shim {shim} is not a file", file=sys.stderr)
            return 2
    try:
        not_applicable = _pairs(args.not_applicable, "--not-applicable")
        forced_missing = _pairs(args.missing, "--missing")
        forced_instrumented = _pairs(args.instrumented, "--instrumented")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = audit(
        args.target, args.profile, args.shim, not_applicable, forced_missing, forced_instrumented
    )
    if args.format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(render(result), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
