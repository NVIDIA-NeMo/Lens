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

"""Add the span helpers a workload profile needs to a telemetry shim.

Usage:
    python3 extend_shim.py --shim <SHIM_PATH> --profile <PROFILE> [--dry-run]
    python3 extend_shim.py --shim <SHIM_PATH> --profile <PROFILE> --create
        --namespace <NAMESPACE> --env-prefix <ENV_PREFIX>

``<SHIM_PATH>`` is a shim rendered by the ``lens-migrate-onelogger`` skill. With
``--create`` and no file at ``<SHIM_PATH>``, the shim is rendered first, from that
skill's template, which must be installed next to this skill. For every span of ``<PROFILE>`` that no function of the shim emits
yet, one helper is written into a marked region at the end of the file:

- a context manager for a span that wraps a block of work,
- a ``*_record(start_time_ns, end_time_ns, ...)`` function for a span that is written
  after the fact (work that ran before telemetry was up, or in the background),
- a ``record_*(span, ...)`` function for an event.

Each helper takes the span's required attributes as positional parameters and the others
as keyword parameters that default to ``None`` (left off the span). Names, constants,
required attributes and the bucket come from this skill's catalog and profile files, so
nothing is typed by hand. A bucketed span sets ``rl.bucket`` itself: the call site cannot
choose it. A span that reclassifies what it wraps (a validation pass) switches the bucket
of every leaf opened inside it.

The region is regenerated whole on every run and holds the helpers of every profile
applied so far, so the command is safe to repeat. Do not edit inside the markers. Spans
that the launch script emits get no helper and are listed.

Exit status: 0 written or up to date, 2 bad arguments, 3 the file is not a shim this
skill can extend, 4 a helper name is already taken by another function in the shim,
5 ``--create`` could not find the ``lens-migrate-onelogger`` skill.
Standard library only; Python 3.9 or newer.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import re
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from semconv_lib import emitted_names, load_catalog, load_profiles  # noqa: E402

BEGIN = "# >>> lens-instrument-semconv: generated helpers. profiles="
END = "# <<< lens-instrument-semconv"
REGION = re.compile(
    r"\n*" + re.escape(BEGIN) + r"(?P<profiles>[a-z0-9,\-]*)\n.*?" + re.escape(END) + r"\n",
    re.DOTALL,
)
REQUIRED_NAMES = ("is_enabled", "_managed_span", "logger", "JOB", "TRAIN", "CKPT", "EVAL", "DETAIL")
REQUIRED_ALIASES = ("_attr", "_span", "_event")
GROUPS = {"job": "JOB", "train": "TRAIN", "ckpt": "CKPT", "eval": "EVAL", "detail": "DETAIL"}
TYPES = {"int": "int", "string": "str", "double": "float", "boolean": "bool"}
PARAM_PREFIXES = ("nv.dl.training.", "nv.dl.", "nemo.gym.", "rl.", "gym.")
WIDTH = 100
STAGE_ONE = Path(__file__).resolve().parent.parent.parent / "lens-migrate-onelogger"

PREAMBLE = '''\
import contextvars  # noqa: E402

_BUCKET_OVERRIDE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "semconv_bucket_override", default=None
)


def _bucket(default: str) -> str:
    """The bucket a leaf is charged to: its own, unless an enclosing span reclassifies it."""
    return _BUCKET_OVERRIDE.get() or default


def _record_span(name: str, start_time_ns: int, end_time_ns: int, attrs: dict[str, Any]) -> None:
    """Emit a span for work that had ended before it could be wrapped."""
    try:
        from nemo.lens import get_tracer

        span = get_tracer(__name__).start_span(name, start_time=int(start_time_ns))
        if attrs:
            _safe_set_span_attributes(span, attrs)
        span.end(end_time=int(end_time_ns))
    except Exception:
        logger.debug("recording a span failed", exc_info=True)
'''


class ShimError(Exception):
    """The file cannot be extended; ``code`` is the exit status."""

    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


def _param(attribute: str) -> str:
    for prefix in PARAM_PREFIXES:
        if attribute.startswith(prefix):
            attribute = attribute[len(prefix) :]
            break
    return attribute.replace(".", "_")


def _docstring(text: str) -> list[str]:
    text = text.replace("\\", "\\\\").replace('"""', "'''")
    # Narrow enough that a one-line docstring still fits with both sets of quotes.
    lines = textwrap.wrap(text, WIDTH - 4 - 6, break_long_words=False, break_on_hyphens=False)
    if len(lines) == 1:
        return [f'    """{lines[0]}"""']
    return [f'    """{lines[0]}', *[f"    {line}" for line in lines[1:]], '    """']


def _signature(name: str, params: list[str], returns: str) -> list[str]:
    one = f"def {name}({', '.join(params)}) -> {returns}:"
    if len(one) <= WIDTH:
        return [one]
    return [f"def {name}(", *[f"    {p}," for p in params], f") -> {returns}:"]


def render_helper(unit: dict, record: dict, catalog: dict) -> str:
    """Source of the helper for one profile row."""
    attributes = catalog["attributes"]
    fixed = unit.get("fixed", {})
    bucket = record.get("bucket")
    bucket_required = any(
        a["name"] == "rl.bucket" and a["requirement"] == "required" for a in record["attributes"]
    )
    refs = [a for a in record["attributes"] if a["name"] != "rl.bucket" and a["name"] not in fixed]
    required = [a for a in refs if a["requirement"] == "required"]
    optional = [a for a in refs if a["requirement"] != "required"]

    def typed(ref: dict, default: bool) -> str:
        kind = TYPES.get(attributes[ref["name"]]["type"], "Any")
        return f"{_param(ref['name'])}: {kind}" + (" | None = None" if default else "")

    def const(name: str) -> str:
        return f"_attr.{attributes[name]['constant']}"

    shape = unit["shape"]
    params = [typed(a, False) for a in required]
    keyword = [typed(a, True) for a in optional]
    if bucket and not bucket_required:
        keyword.append("bucketed: bool = True")
    if shape == "record":
        params = ["start_time_ns: int", "end_time_ns: int", *params]
    elif shape == "event":
        params = ["span: Any", *params]
    if keyword:
        params = [*params, "*", *keyword]

    doc = [record["brief"].rstrip(".") + "."]
    if bucket:
        doc.append(f"Leaf, charged to `{bucket}`.")
    if unit.get("reclassifies"):
        doc.append(f"Every leaf opened inside it is charged to `{unit['reclassifies']}`.")
    if shape == "record":
        doc.append("Written after the fact from two wall-clock times in nanoseconds.")
    if bucket and not bucket_required:
        doc.append("Pass `bucketed=False` where the span wraps other bucketed work.")
    doc.append(f"Registry: `{unit['span']}`.")

    entries = []
    if bucket and bucket_required:
        entries.append(f'{const("rl.bucket")}: _bucket("{bucket}"),')
    for name, value in fixed.items():
        entries.append(f"{const(name)}: {value!r},".replace("'", '"'))
    entries += [f"{const(a['name'])}: {_param(a['name'])}," for a in required]
    body: list[str] = []
    conditional = bool(optional) or bool(bucket and not bucket_required)
    has_attrs = bool(entries) or conditional
    if entries:
        body += ["    attrs: dict[str, Any] = {", *[f"        {e}" for e in entries], "    }"]
    elif conditional:
        body.append("    attrs: dict[str, Any] = {}")
    if bucket and not bucket_required:
        body += ["    if bucketed:", f'        attrs[{const("rl.bucket")}] = _bucket("{bucket}")']
    for ref in optional:
        param = _param(ref["name"])
        body += [f"    if {param} is not None:", f"        attrs[{const(ref['name'])}] = {param}"]

    lines: list[str] = []
    constant = record["constant"]
    if shape == "block":
        group = GROUPS[unit["group"]]
        lines += ["@contextmanager", *_signature(unit["helper"], params, "Iterator[Any]")]
        lines += _docstring(" ".join(doc))
        lines += [f"    if not is_enabled({group}):", "        yield None", "        return", *body]
        spread = ", **attrs" if has_attrs else ""
        lines.append(f"    with _managed_span({group}, _span.{constant}{spread}) as span:")
        if unit.get("reclassifies"):
            lines += [
                f'        previous = _BUCKET_OVERRIDE.set("{unit["reclassifies"]}")',
                "        try:",
                "            yield span",
                "        finally:",
                "            _BUCKET_OVERRIDE.reset(previous)",
            ]
        else:
            lines.append("        yield span")
    elif shape == "record":
        group = GROUPS[unit["group"]]
        lines += _signature(unit["helper"], params, "None")
        lines += _docstring(" ".join(doc))
        lines += [f"    if not is_enabled({group}):", "        return", *body]
        passed = "attrs" if has_attrs else "{}"
        lines.append(f"    _record_span(_span.{constant}, start_time_ns, end_time_ns, {passed})")
    elif shape == "event":
        lines += _signature(unit["helper"], params, "None")
        lines += _docstring(" ".join(doc))
        lines += ["    if span is None:", "        return", *body]
        lines += [
            "    try:",
            f"        span.add_event(_event.{constant}, attributes=attrs)",
            "    except Exception:",
            f'        logger.debug("{unit["helper"]} failed", exc_info=True)',
        ]
    else:
        raise ValueError(f"no helper for shape {shape!r}")
    return "\n".join(lines) + "\n"


def existing_helpers(source: str) -> tuple[dict[str, str], set[str]]:
    """(constant → function that references it, every module-level name) of ``source``."""
    tree = ast.parse(source)
    by_constant: dict[str, str] = {}
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            for inner in ast.walk(node):
                if (
                    isinstance(inner, ast.Attribute)
                    and isinstance(inner.value, ast.Name)
                    and inner.value.id in ("_span", "_event")
                ):
                    by_constant.setdefault(inner.attr, node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(t.id for t in targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.If):
            for inner in ast.walk(node):
                if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.add(inner.name)
    return by_constant, names


def extend(source: str, profile: str) -> tuple[str, dict]:
    """The shim source with ``profile``'s helpers in the region, and what was done."""
    catalog = load_catalog()
    profiles = load_profiles()["profiles"]
    registered = emitted_names(catalog)

    match = REGION.search(source)
    applied = [p for p in (match.group("profiles").split(",") if match else []) if p]
    base = (source[: match.start()] + source[match.end() :]) if match else source
    base = base.rstrip("\n") + "\n"
    by_constant, names = existing_helpers(base)
    missing = [n for n in REQUIRED_NAMES if n not in names]
    missing += [a for a in REQUIRED_ALIASES if f"as {a}\n" not in base]
    if missing:
        raise ShimError(
            "not a shim rendered by lens-migrate-onelogger (missing: "
            + ", ".join(missing)
            + "). Render one with render_shim.py, then repeat.",
            3,
        )
    wanted = sorted(set(applied) | {profile}, key=list(profiles).index)

    report: dict = {"added": [], "kept": [], "external": [], "profiles": wanted}
    blocks: list[str] = []
    done: dict[str, str] = {}
    for name in wanted:
        for unit in profiles[name]["units"]:
            span = unit["span"]
            if span is None:
                continue
            if unit["shape"] == "external":
                if name == profile and span not in report["external"]:
                    report["external"].append(span)
                continue
            constant = registered[span]["constant"]
            if constant in by_constant:
                if name == profile:
                    report["kept"].append((by_constant[constant], span))
                continue
            if constant in done:
                continue
            helper = unit["helper"]
            if helper in names:
                raise ShimError(
                    f"helper name {helper}() for {span} is already taken by another function "
                    "in the shim; rename that function, then repeat.",
                    4,
                )
            done[constant] = helper
            blocks.append(render_helper(unit, registered[span], catalog))
            if name == profile:
                report["added"].append((helper, span))
    if not blocks:
        return base, report
    region = "\n\n\n".join(
        [
            BEGIN + ",".join(wanted) + "\n"
            "# Written by extend_shim.py from the Lens semconv registry. Do not edit between the\n"
            "# markers: rerun extend_shim.py instead. Package-specific helpers stay above.",
            PREAMBLE.rstrip("\n"),
            *[block.rstrip("\n") for block in blocks],
        ]
    )
    return base + "\n\n" + region + "\n\n\n" + END + "\n", report


def render_base(namespace: str, env_prefix: str) -> str:
    """The stage-one shim for ``namespace``, from the ``lens-migrate-onelogger`` skill."""
    script = STAGE_ONE / "scripts" / "render_shim.py"
    if not script.is_file():
        raise ShimError(
            f"the shim template ships with the lens-migrate-onelogger skill, expected at "
            f"{STAGE_ONE}. Install that skill next to this one, then repeat.",
            5,
        )
    spec = importlib.util.spec_from_file_location("_render_shim", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        return module.render(namespace, env_prefix)
    except ValueError as exc:
        raise ShimError(str(exc), 2) from exc


def main(argv: list[str] | None = None) -> int:
    profiles = load_profiles()["profiles"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shim", required=True, type=Path, help="the telemetry shim to extend")
    parser.add_argument("--profile", required=True, choices=sorted(profiles))
    parser.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    parser.add_argument("--create", action="store_true", help="render the shim if it is absent")
    parser.add_argument("--namespace", help="with --create: span-group namespace, e.g. mytrainer")
    parser.add_argument("--env-prefix", help="with --create: env var prefix, e.g. MYTRAINER_OTEL")
    args = parser.parse_args(argv)
    created = False
    try:
        if args.shim.is_file():
            source = args.shim.read_text(encoding="utf-8")
        elif args.create and args.namespace and args.env_prefix and not args.shim.exists():
            source = render_base(args.namespace, args.env_prefix)
            created = True
        else:
            print(
                f"error: {args.shim} is not a file. To render a new shim there, pass "
                "--create --namespace <NAMESPACE> --env-prefix <ENV_PREFIX>.",
                file=sys.stderr,
            )
            return 2
        text, report = extend(source, args.profile)
    except ShimError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.code
    except SyntaxError as exc:
        print(f"error: {args.shim} does not parse: {exc}", file=sys.stderr)
        return 3
    for helper, span in report["added"]:
        print(f"added     {helper}()  →  {span}")
    for helper, span in report["kept"]:
        print(f"kept      {helper}()  →  {span}")
    for span in report["external"]:
        print(f"external  {span}  (emitted by the launch script; no helper)")
    if args.dry_run:
        print(f"dry run: {args.shim} not written")
        return 0
    if text == source and not created:
        print(f"up to date: {args.shim}")
        return 0
    args.shim.parent.mkdir(parents=True, exist_ok=True)
    args.shim.write_text(text, encoding="utf-8")
    print(f"wrote {args.shim} (profiles: {', '.join(report['profiles'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
