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

"""Inventory OneLogger callback call sites and the Lens span each one maps to.

Usage:
    python3 find_onelogger_calls.py <TARGET_PATH> [--json] [--all-receivers]

Read-only. Parses every ``*.py`` file under ``<TARGET_PATH>`` (a file or a directory)
and prints one row per OneLogger timer call site: where the start and end callbacks
are, whether the pair sits in one function (``same-scope``) or two (``split``), and the
``nemo.lens.semconv.spans`` constant and shim helper that ``references/onelogger_span_map.json``
assigns to it. It also lists the OneLogger config keys that become resource attributes,
any module that already imports ``nemo.lens`` or ``opentelemetry``, and under
``UNMAPPED TIMERS`` every timer the map does not know: a callback a subclass or fork
added (``on_<name>_start`` / ``on_<name>_end``) or the timer used directly
(``_on_start("<name>")``, ``timer.start("<name>")``), on an object that also receives
mapped callbacks.

By default a file is scanned only if its text mentions ``one_logger`` or ``onelogger``,
so that a Lightning ``super().on_train_batch_start()`` is not mistaken for a OneLogger
call. ``--all-receivers`` drops that filter. A file the filter left out that still calls
a mapped callback on an object (a loop that receives the OneLogger object as a
parameter) is listed under ``UNSCANNED FILES``: its timers are not in the table.

Exit status: 0 when the scan ran (even with nothing found), 2 on a bad path.
Standard library only; Python 3.9 or newer.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

MAP_PATH = Path(__file__).resolve().parent.parent / "references" / "onelogger_span_map.json"
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "build",
    "dist",
    "site-packages",
    ".tox",
}
# Receivers that are the enclosing class, not a OneLogger object: a Lightning hook
# calling ``super().on_train_batch_start()``, or a wrapper class's own methods.
OWN_RECEIVERS = frozenset({"self", "super()", "cls"})
FRAMEWORK_IMPORTS = {
    "pytorch_lightning": "lightning",
    "lightning": "lightning",
    "transformers": "transformers",
    "megatron": "megatron",
}


def load_map(path: Path = MAP_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def effective_timers(span_map: dict, callbacks_seen: set[str]) -> list[dict]:
    """The timer records, with ``override_when_present`` applied for what the code calls."""
    out = []
    for timer in span_map["timers"]:
        record = {k: v for k, v in timer.items() if k != "override_when_present"}
        override = timer.get("override_when_present")
        if override and override["callback"] in callbacks_seen:
            record.update({k: v for k, v in override.items() if k != "callback"})
        out.append(record)
    return out


def python_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    files = []
    for path in sorted(target.rglob("*.py")):
        if not any(part in SKIP_DIRS for part in path.relative_to(target).parts):
            files.append(path)
    return files


def _receiver(func: ast.AST) -> str | None:
    """The object a method is called on, as source text; ``None`` for a plain function."""
    if not isinstance(func, ast.Attribute):
        return None
    try:
        return ast.unparse(func.value)
    except Exception:  # pragma: no cover - unparse fails only on malformed trees
        return None


def unscanned_callbacks(sites: list[dict]) -> list[dict]:
    """The call sites of a file the ``one_logger`` filter left out that look like OneLogger.

    A mapped callback called on an object other than the enclosing class is most often
    the OneLogger object under another name, passed in from the module that built it.
    """
    return [s for s in sites if s["receiver"] and s["receiver"] not in OWN_RECEIVERS]


def unscanned_entry(rel: str, sites: list[dict]) -> dict:
    return {
        "file": rel,
        "calls": len(sites),
        "callbacks": sorted({s["callback"] for s in sites}),
        "first_line": min(s["line"] for s in sites),
    }


def _unmapped_timer(call: dict, receivers: set[str]) -> tuple[str, str] | None:
    """``(timer name, "start" | "end")`` when ``call`` times something the map lacks.

    Three spellings count, all on an object that also receives mapped callbacks:
    ``x.on_<name>_start()`` / ``x.on_<name>_end()`` (a callback a subclass or fork added),
    ``x._on_start("<name>")`` / ``x._on_end("<name>")`` and
    ``x.timer.start("<name>")`` / ``x.timer.stop("<name>")`` (the timer used directly).
    """
    method, receiver, name_arg = call["method"], call["receiver"], call["name_arg"]
    if receiver in receivers:
        for suffix, edge in (("_start", "start"), ("_end", "end")):
            if (
                method.startswith("on_")
                and method.endswith(suffix)
                and len(method) > 3 + len(suffix)
            ):
                return method[3 : -len(suffix)], edge
        if method in ("_on_start", "_on_end") and name_arg:
            return name_arg, "start" if method == "_on_start" else "end"
    if (
        method in ("start", "stop")
        and name_arg
        and receiver.endswith(".timer")
        and receiver[: -len(".timer")] in receivers
    ):
        return name_arg, "start" if method == "start" else "end"
    return None


class _Scan(ast.NodeVisitor):
    """Collect callback call sites, imports and OneLogger config dicts from one module."""

    def __init__(self, callbacks: set[str], marker_keys: set[str]) -> None:
        self.callbacks = callbacks
        self.marker_keys = marker_keys
        self.scope: list[str] = []
        self.sites: list[dict] = []
        self.other_calls: list[dict] = []
        self.imports: set[str] = set()
        self.config_dicts: list[dict] = []

    def _visit_scope(self, node: ast.AST) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = _visit_scope
    visit_AsyncFunctionDef = _visit_scope
    visit_ClassDef = _visit_scope

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imports.add(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and node.level == 0:
            self.imports.add(node.module)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        receiver = _receiver(func)
        if name in self.callbacks:
            self.sites.append(
                {
                    "callback": name,
                    "line": node.lineno,
                    "function": ".".join(self.scope) or "<module>",
                    "receiver": receiver,
                }
            )
        elif receiver is not None:
            first = node.args[0] if node.args else None
            literal = first.value if isinstance(first, ast.Constant) else None
            self.other_calls.append(
                {
                    "method": name,
                    "line": node.lineno,
                    "receiver": receiver,
                    "name_arg": literal if isinstance(literal, str) else None,
                }
            )
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        keys = [
            k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)
        ]
        if self.marker_keys.intersection(keys):
            self.config_dicts.append({"line": node.lineno, "keys": keys})
        self.generic_visit(node)


def scan(target: Path, span_map: dict, all_receivers: bool = False) -> dict:
    """Scan ``target`` and return the inventory as plain data."""
    callbacks = set()
    for timer in span_map["timers"]:
        callbacks.add(timer["start"])
        if timer["end"]:
            callbacks.add(timer["end"])
    marker_keys = set(span_map["config"]["marker_keys"])
    root = target if target.is_dir() else target.parent

    sites: list[dict] = []
    other_calls: list[dict] = []
    config_dicts: list[dict] = []
    lens_importers: list[str] = []
    otel_importers: list[str] = []
    frameworks: set[str] = set()
    unparsed: list[str] = []
    unscanned: list[dict] = []
    files = python_files(target)

    for path in files:
        rel = str(path.relative_to(root))
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
        except (SyntaxError, UnicodeDecodeError):
            unparsed.append(rel)
            continue
        visitor = _Scan(callbacks, marker_keys)
        visitor.visit(tree)
        for module in sorted(visitor.imports):
            top = module.split(".")[0]
            is_lens = module == "nemo.lens" or module.startswith("nemo.lens.")
            if is_lens and rel not in lens_importers:
                lens_importers.append(rel)
            if top == "opentelemetry" and rel not in otel_importers:
                otel_importers.append(rel)
            if top in FRAMEWORK_IMPORTS:
                frameworks.add(FRAMEWORK_IMPORTS[top])
        lowered = source.lower()
        if not all_receivers and "one_logger" not in lowered and "onelogger" not in lowered:
            left_out = unscanned_callbacks(visitor.sites)
            if left_out:
                unscanned.append(unscanned_entry(rel, left_out))
            continue
        for site in visitor.sites:
            sites.append({**site, "file": rel})
        for call in visitor.other_calls:
            other_calls.append({**call, "file": rel})
        for found in visitor.config_dicts:
            config_dicts.append({**found, "file": rel})

    callbacks_seen = {s["callback"] for s in sites}
    timers = effective_timers(span_map, callbacks_seen)
    rows: list[dict] = []
    unpaired: list[str] = []
    for timer in timers:
        starts = [s for s in sites if s["callback"] == timer["start"]]
        ends = [s for s in sites if timer["end"] and s["callback"] == timer["end"]]
        used: set[int] = set()
        for start in starts:
            row = {
                "timer": timer["timer"],
                "match": timer["match"],
                "start": f"{start['file']}:{start['line']}",
                "end": "-",
                "pairing": "point" if timer["end"] is None else "unpaired",
                "spans": timer["spans"],
                "helpers": timer["helpers"],
                "optional_helpers": timer.get("optional_helpers", []),
                "placement": timer.get("placement", "pair"),
                "function": start["function"],
                "note": timer["note"],
            }
            if timer["end"] is not None:
                same = [
                    (i, e)
                    for i, e in enumerate(ends)
                    if i not in used
                    and e["file"] == start["file"]
                    and e["function"] == start["function"]
                    and e["line"] > start["line"]
                ]
                if same:
                    index, end = min(same, key=lambda pair: pair[1]["line"])
                    used.add(index)
                    row["end"] = f"{end['file']}:{end['line']}"
                    row["pairing"] = "same-scope"
                else:
                    other = [(i, e) for i, e in enumerate(ends) if i not in used]
                    if other:
                        index, end = other[0]
                        used.add(index)
                        row["end"] = f"{end['file']}:{end['line']}"
                        row["pairing"] = "split"
                    else:
                        unpaired.append(f"{timer['start']} at {row['start']} has no {timer['end']}")
            rows.append(row)
        for i, end in enumerate(ends):
            if i not in used:
                unpaired.append(
                    f"{timer['end']} at {end['file']}:{end['line']} has no {timer['start']}"
                )

    resource = span_map["config"]["resource_attributes"]
    not_carried = span_map["config"]["not_carried"]
    config = []
    for found in config_dicts:
        config.append(
            {
                "location": f"{found['file']}:{found['line']}",
                "resource_attributes": {k: resource[k] for k in found["keys"] if k in resource},
                "not_carried": [k for k in found["keys"] if k in not_carried],
            }
        )

    # Timers the map does not know: same receiver as a mapped callback, another name.
    # ``self`` and ``super()`` are left out so a Lightning hook or a wrapper class's own
    # methods are not read as OneLogger timers.
    receivers = {s["receiver"] for s in sites if s["receiver"]} - OWN_RECEIVERS
    unmapped: dict[str, dict] = {}
    for call in other_calls:
        found = _unmapped_timer(call, receivers)
        if found is None:
            continue
        name, edge = found
        entry = unmapped.setdefault(name, {"timer": name, "start": [], "end": []})
        entry[edge].append(f"{call['file']}:{call['line']}")

    counts = {level: 0 for level in span_map["match_levels"]}
    for timer in timers:
        if any(r["timer"] == timer["timer"] for r in rows):
            counts[timer["match"]] += 1
    return {
        "target": str(target),
        "files_scanned": len(files),
        "call_sites": len(sites),
        "variant": "cosmos" if "on_train_step_start" in callbacks_seen else "standard",
        "rows": rows,
        "timers_not_found": [
            t["timer"] for t in timers if not any(r["timer"] == t["timer"] for r in rows)
        ],
        "config": config,
        "lens_importers": lens_importers,
        "otel_importers": otel_importers,
        "frameworks": sorted(frameworks),
        "unpaired": unpaired,
        "unmapped": [unmapped[name] for name in sorted(unmapped)],
        "unparsed": unparsed,
        "unscanned": unscanned,
        "match_counts": counts,
    }


def render(inventory: dict) -> str:
    """The fixed-format text report."""
    lines = [
        f"OneLogger inventory: {inventory['target']}",
        f"files scanned: {inventory['files_scanned']}   "
        f"OneLogger call sites: {inventory['call_sites']}   variant: {inventory['variant']}",
        "",
    ]
    header = ("TIMER", "MATCH", "START", "END", "PAIRING", "SPAN", "HELPER")
    table = [header]
    for row in inventory["rows"]:
        table.append(
            (
                row["timer"],
                row["match"],
                row["start"],
                row["end"],
                row["pairing"],
                " > ".join(row["spans"]) or "-",
                ", ".join(row["helpers"]) or "-",
            )
        )
    widths = [max(len(r[i]) for r in table) for i in range(len(header))]
    for r in table:
        lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(r)).rstrip())
    if not inventory["rows"]:
        lines.append("(no OneLogger callback calls found)")

    lines += ["", "CONFIG"]
    if not inventory["config"]:
        lines.append("(no OneLogger config dict found)")
    for found in inventory["config"]:
        lines.append(f"config dict at {found['location']}")
        for key, constant in found["resource_attributes"].items():
            lines.append(f"  {key} -> {constant} (resource attribute)")
        if found["not_carried"]:
            lines.append(f"  not carried: {', '.join(found['not_carried'])}")

    lines += ["", "EXISTING TELEMETRY"]
    lines.append(f"nemo.lens importers: {', '.join(inventory['lens_importers']) or 'none'}")
    lines.append(f"opentelemetry importers: {', '.join(inventory['otel_importers']) or 'none'}")
    lines.append(f"frameworks: {', '.join(inventory['frameworks']) or 'none'}")

    lines += ["", "UNPAIRED"]
    lines += inventory["unpaired"] or ["none"]

    lines += ["", "UNMAPPED TIMERS"]
    for entry in inventory["unmapped"]:
        lines.append(
            f"{entry['timer']}  start: {', '.join(entry['start']) or '-'}  "
            f"end: {', '.join(entry['end']) or '-'}"
        )
    if not inventory["unmapped"]:
        lines.append("none")
    if inventory["unparsed"]:
        lines += ["", "UNPARSED", *inventory["unparsed"]]
    if inventory["unscanned"]:
        lines += ["", "UNSCANNED FILES"]
        for entry in inventory["unscanned"]:
            lines.append(
                f"{entry['file']}:{entry['first_line']}  {entry['calls']} call(s) to "
                f"{', '.join(entry['callbacks'])}"
            )
        lines.append(
            "These files never mention one_logger, so their calls are not in the table "
            "above. If the object is OneLogger's, rerun with --all-receivers."
        )

    counts = inventory["match_counts"]
    found = sum(counts.values())
    lines += [
        "",
        f"--- timers found: {found} ({counts['exact']} exact, {counts['partial']} partial, "
        f"{counts['gap']} gap, {counts['derived']} derived); unpaired: {len(inventory['unpaired'])}; "
        f"unmapped: {len(inventory['unmapped'])}; "
        f"nemo.lens importers: {len(inventory['lens_importers'])}"
        + (f"; unscanned files: {len(inventory['unscanned'])}" if inventory["unscanned"] else ""),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", type=Path, help="file or directory to scan")
    parser.add_argument("--json", action="store_true", help="print the inventory as JSON")
    parser.add_argument(
        "--all-receivers",
        action="store_true",
        help="also scan files that never mention one_logger / onelogger",
    )
    args = parser.parse_args(argv)
    if not args.target.exists():
        print(f"error: {args.target} does not exist", file=sys.stderr)
        return 2
    inventory = scan(args.target, load_map(), all_receivers=args.all_receivers)
    print(json.dumps(inventory, indent=2) if args.json else render(inventory))
    return 0


if __name__ == "__main__":
    sys.exit(main())
