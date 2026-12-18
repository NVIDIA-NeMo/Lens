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

"""Check a codebase after Lens spans were added next to its OneLogger callbacks.

Usage:
    python3 check_migration.py <TARGET_PATH> --shim <SHIM_PATH> [--baseline <BASELINE_PATH>]
        [--all-receivers] [--not-onelogger <FILE>]...

Read-only. Four checks, each printed as PASS or FAIL with the offending ``file:line``:

- ``shim-only-importer``  ``<SHIM_PATH>`` is the only module under ``<TARGET_PATH>`` that
  imports ``nemo.lens`` or ``opentelemetry``.
- ``no-literal-names``    no ``"nv.…"`` string literal outside the shim, and none in the
  shim except the package's own ``nv.<namespace>.*`` names and its ``SERVICE_NAME`` (a
  service name is not a registry name). Registry names are imported.
- ``hooks``               every OneLogger timer that has a Lens span has its shim helper
  at the call site: the start callback inside ``with <helper>(...)``, or
  ``begin(<helper>, ...)`` in the same function for a pair split across functions.
- ``onelogger-kept``      with ``--baseline`` (a copy of the tree from before the change),
  every OneLogger callback is still called the same number of times.

A file counts as OneLogger code only if its text mentions ``one_logger`` or ``onelogger``,
as in ``find_onelogger_calls.py``. A file that does not, and still calls a mapped callback
on an object, fails ``hooks``: nothing in it was checked. Pass ``--all-receivers`` when
that object is OneLogger's (use it for the inventory too), or ``--not-onelogger <FILE>``
(a path relative to ``<TARGET_PATH>``, repeatable) when the calls belong to something else.

Exit status: 0 all checks pass, 1 a check failed, 2 bad arguments.
Standard library only; Python 3.9 or newer.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from find_onelogger_calls import (  # noqa: E402
    _receiver,
    effective_timers,
    load_map,
    python_files,
    unscanned_callbacks,
    unscanned_entry,
)

NV_NAME = re.compile(r"^nv\.[a-z0-9_]+(\.[a-z0-9_]+)+$")


def _call_name(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)


def _ref_name(node: ast.AST) -> str | None:
    """The name a bare reference such as ``telemetry.iteration_span`` points at."""
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", None)


class _Module:
    """One parsed file, with parent links so a call's enclosing blocks can be read."""

    def __init__(self, path: Path, rel: str) -> None:
        self.path = path
        self.rel = rel
        self.source = path.read_text(encoding="utf-8")
        self.tree = ast.parse(self.source, filename=str(path))
        self.parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(self.tree):
            for child in ast.iter_child_nodes(parent):
                self.parents[child] = parent

    def mentions_onelogger(self) -> bool:
        lowered = self.source.lower()
        return "one_logger" in lowered or "onelogger" in lowered

    def imports(self) -> set[str]:
        found = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                found.add(node.module)
        return found

    def calls(self) -> list[ast.Call]:
        return [n for n in ast.walk(self.tree) if isinstance(n, ast.Call)]

    def ancestors(self, node: ast.AST):
        while node in self.parents:
            node = self.parents[node]
            yield node

    def enclosing_with_helpers(self, node: ast.AST) -> set[str]:
        names = set()
        for ancestor in self.ancestors(node):
            if isinstance(ancestor, (ast.With, ast.AsyncWith)):
                for item in ancestor.items:
                    name = _call_name(item.context_expr)
                    if name:
                        names.add(name)
        return names

    def enclosing_function(self, node: ast.AST) -> ast.AST:
        for ancestor in self.ancestors(node):
            if isinstance(ancestor, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return ancestor
        return self.tree

    def in_finally(self, node: ast.AST) -> bool:
        child = node
        for ancestor in self.ancestors(node):
            if isinstance(ancestor, ast.Try) and any(child is n for n in ancestor.finalbody):
                return True
            child = ancestor
        return False


def _load(target: Path) -> tuple[list[_Module], list[str]]:
    root = target if target.is_dir() else target.parent
    modules, unparsed = [], []
    for path in python_files(target):
        rel = str(path.relative_to(root))
        try:
            modules.append(_Module(path, rel))
        except (SyntaxError, UnicodeDecodeError):
            unparsed.append(rel)
    return modules, unparsed


def _onelogger_calls(
    modules: list[_Module], callbacks: set[str], all_receivers: bool = False
) -> list[tuple[_Module, ast.Call]]:
    found = []
    for module in modules:
        if not all_receivers and not module.mentions_onelogger():
            continue
        for call in module.calls():
            if _call_name(call) in callbacks:
                found.append((module, call))
    return found


def _unscanned(modules: list[_Module], callbacks: set[str], excluded: set[str]) -> list[dict]:
    """Files the ``one_logger`` filter leaves out that call a mapped callback on an object."""
    found = []
    for module in modules:
        if module.mentions_onelogger() or module.rel in excluded:
            continue
        sites = [
            {"callback": _call_name(call), "line": call.lineno, "receiver": _receiver(call.func)}
            for call in module.calls()
            if _call_name(call) in callbacks
        ]
        left_out = unscanned_callbacks(sites)
        if left_out:
            found.append(unscanned_entry(module.rel, left_out))
    return found


def check(
    target: Path,
    shim: Path,
    baseline: Path | None = None,
    all_receivers: bool = False,
    not_onelogger: list[str] | None = None,
) -> list[dict]:
    """Run every check; return one ``{name, ok, summary, details}`` record per check."""
    span_map = load_map()
    callbacks = set()
    for timer in span_map["timers"]:
        callbacks.add(timer["start"])
        if timer["end"]:
            callbacks.add(timer["end"])

    modules, unparsed = _load(target)
    shim_path = shim.resolve()
    shim_module = next((m for m in modules if m.path.resolve() == shim_path), None)
    others = [m for m in modules if m is not shim_module]
    results = []

    # shim-only-importer
    details = [f"{rel}: could not be parsed" for rel in unparsed]
    if shim_module is None:
        details.append(f"{shim}: not found under {target}")
    for module in others:
        for name in sorted(module.imports()):
            top = name.split(".")[0]
            if name == "nemo.lens" or name.startswith("nemo.lens.") or top == "opentelemetry":
                details.append(f"{module.rel}: imports {name}")
    results.append(
        {
            "name": "shim-only-importer",
            "ok": not details,
            "summary": f"{shim.name} is the only module importing nemo.lens or opentelemetry",
            "details": details,
        }
    )

    # no-literal-names
    details = []
    namespace = None
    service_name = None  # the node, not the text: the same text elsewhere is still a literal
    if shim_module is not None:
        for node in ast.walk(shim_module.tree):
            if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)):
                continue
            targets = {getattr(t, "id", None) for t in node.targets}
            if "NAMESPACE" in targets:
                namespace = node.value.value
            if "SERVICE_NAME" in targets:
                service_name = node.value
    for module in modules:
        for node in ast.walk(module.tree):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                continue
            if not NV_NAME.match(node.value):
                continue
            private = namespace is not None and node.value.startswith(f"nv.{namespace}.")
            if module is shim_module and (private or node is service_name):
                continue
            details.append(f'{module.rel}:{node.lineno}: literal "{node.value}"')
    results.append(
        {
            "name": "no-literal-names",
            "ok": not details,
            "summary": 'no "nv.*" name is typed as a string literal',
            "details": details,
        }
    )

    # hooks
    sites = _onelogger_calls(others, callbacks, all_receivers)
    seen = {_call_name(call) for _, call in sites}
    all_called = {
        _call_name(call) for module in others for call in module.calls() if _call_name(call)
    }
    details = []
    covered = 0
    for timer in effective_timers(span_map, seen):
        starts = [(m, c) for m, c in sites if _call_name(c) == timer["start"]]
        if not starts or not timer["helpers"]:
            continue
        placement = timer.get("placement", "pair")
        for module, call in starts:
            where = f"{module.rel}:{call.lineno}"
            function = module.enclosing_function(call)
            in_function = [n for n in ast.walk(function) if isinstance(n, ast.Call)]
            called_here = {_call_name(n) for n in in_function}
            begun_here = {
                _ref_name(n.args[0]) for n in in_function if _call_name(n) == "begin" and n.args
            }
            if timer["timer"] == "app_run":
                missing = []
                if "setup" not in all_called:
                    missing.append("no setup() call")
                finally_shutdown = any(
                    _call_name(c) == "shutdown" and m.in_finally(c)
                    for m in others
                    for c in m.calls()
                )
                if not finally_shutdown:
                    missing.append("no shutdown() in a finally block")
                if missing:
                    details.append(f"{where}: {timer['start']}: {'; '.join(missing)}")
                else:
                    covered += 1
            elif placement == "loop-body":
                helper = timer["helpers"][0]
                used = helper in all_called or any(
                    _call_name(c) == "begin" and c.args and _ref_name(c.args[0]) == helper
                    for m in others
                    for c in m.calls()
                )
                if used:
                    covered += 1
                else:
                    details.append(f"{where}: {timer['start']}: no {helper} on the loop body")
            elif placement == "point":
                missing = [h for h in timer["helpers"][:1] if h not in called_here]
                missing += [h for h in timer["helpers"][1:] if h not in all_called]
                if missing:
                    details.append(f"{where}: {timer['start']}: no {', '.join(missing)} call")
                else:
                    covered += 1
            else:
                helper = timer["helpers"][0]
                if helper in module.enclosing_with_helpers(call) or helper in begun_here:
                    covered += 1
                else:
                    details.append(
                        f"{where}: {timer['start']} is not inside `with {helper}(...)` "
                        f"and the function has no begin({helper}, ...)"
                    )
    if not all_receivers:
        excluded = {str(Path(name)) for name in not_onelogger or []}
        for entry in _unscanned(others, callbacks, excluded):
            details.append(
                f"{entry['file']}:{entry['first_line']}: {entry['calls']} call(s) to "
                f"{', '.join(entry['callbacks'])} in a file that never mentions one_logger: "
                "not checked. Pass --all-receivers if the object is OneLogger's, "
                f"or --not-onelogger {entry['file']} if it is not"
            )
    results.append(
        {
            "name": "hooks",
            "ok": not details and covered > 0,
            "summary": f"{covered} OneLogger call site(s) have their Lens helper",
            "details": details
            or ([] if covered else ["no OneLogger call site with a Lens span found"]),
        }
    )

    # onelogger-kept
    if baseline is not None:
        now = Counter(_call_name(call) for _, call in sites)
        base_modules, _ = _load(baseline)
        before = Counter(
            _call_name(call) for _, call in _onelogger_calls(base_modules, callbacks, all_receivers)
        )
        details = [
            f"{name}: {before[name]} call(s) in the baseline, {now[name]} now"
            for name in sorted(set(before) | set(now))
            if before[name] != now[name]
        ]
        results.append(
            {
                "name": "onelogger-kept",
                "ok": not details and sum(before.values()) > 0,
                "summary": f"{sum(now.values())} OneLogger call(s), {sum(before.values())} in the baseline",
                "details": details
                or ([] if before else ["the baseline has no OneLogger callback calls"]),
            }
        )
    return results


def render(target: Path, shim: Path, results: list[dict]) -> str:
    lines = [f"check_migration: {target} (shim: {shim})"]
    for result in results:
        status = "PASS" if result["ok"] else "FAIL"
        lines.append(f"{status}  {result['name']:<20}{result['summary']}")
        lines += [f"      {detail}" for detail in result["details"]]
    failures = sum(1 for r in results if not r["ok"])
    lines.append(f"--- {failures} failure(s): {'PASS' if failures == 0 else 'FAIL'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", type=Path, help="file or directory that was migrated")
    parser.add_argument("--shim", type=Path, required=True, help="path of the telemetry shim")
    parser.add_argument("--baseline", type=Path, help="copy of the tree from before the change")
    parser.add_argument(
        "--all-receivers",
        action="store_true",
        help="also check files that never mention one_logger / onelogger",
    )
    parser.add_argument(
        "--not-onelogger",
        action="append",
        default=[],
        metavar="FILE",
        help="a file, relative to the target, whose callback calls are not OneLogger's",
    )
    args = parser.parse_args(argv)
    for path in (args.target, args.baseline):
        if path is not None and not path.exists():
            print(f"error: {path} does not exist", file=sys.stderr)
            return 2
    results = check(args.target, args.shim, args.baseline, args.all_receivers, args.not_onelogger)
    print(render(args.target, args.shim, results))
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
