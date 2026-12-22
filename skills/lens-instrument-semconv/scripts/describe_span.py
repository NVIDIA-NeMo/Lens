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

"""Print what the registry says about a span, for comparing with what the code does.

Usage:
    python3 describe_span.py <SPAN_NAME>...
    python3 describe_span.py --profile <PROFILE>

Read-only. For each name: its brief and note, its bucket, the attributes it references
with their requirement level and meaning, and with ``--profile`` what the profile adds
(how often it occurs, which process emits it, its parent, how the name is narrower than
the unit of work). This is the text a span's placement is checked against.

Exit status: 0, 2 bad arguments or a name the registry does not hold.
Standard library only; Python 3.9 or newer.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from semconv_lib import emitted_names, load_catalog, load_profiles  # noqa: E402


def describe(name: str, record: dict, catalog: dict, unit: dict | None = None) -> str:
    def wrap(label: str, text: str) -> list[str]:
        body = textwrap.wrap(text, 92) or [""]
        return [f"  {label:<10} {body[0]}", *[f"  {'':<10} {line}" for line in body[1:]]]

    lines = [f"{name}  ({record['kind']}, constant {record['constant']})"]
    lines += wrap("brief", record["brief"])
    if record["note"]:
        lines += wrap("note", record["note"])
    if record["kind"] == "span":
        lines += wrap("bucket", record.get("bucket") or "none (not counted in a bucket rollup)")
    for ref in record["attributes"]:
        attribute = catalog["attributes"].get(ref["name"], {})
        level = ref["requirement"] + (f" ({ref['condition']})" if ref.get("condition") else "")
        lines += wrap("attribute", f"{ref['name']} [{level}] {attribute.get('brief', '')}")
    if unit:
        lines += wrap("unit", unit["unit"])
        lines += wrap("occurs", f"once per {unit['per']}; emitted by: {unit['where']}")
        if unit.get("parent"):
            lines += wrap("parent", unit["parent"])
        if unit.get("when"):
            lines += wrap("only when", unit["when"])
        if unit.get("narrow"):
            lines += wrap("narrower", unit["narrow"])
        if unit.get("reclassifies"):
            lines += wrap("reclassify", f"leaves inside it are charged to {unit['reclassifies']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    profiles = load_profiles()["profiles"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="registered span or event names")
    parser.add_argument("--profile", choices=sorted(profiles))
    args = parser.parse_args(argv)
    if not args.names and not args.profile:
        parser.print_usage(sys.stderr)
        return 2
    catalog = load_catalog()
    registered = emitted_names(catalog)
    units: dict[str, dict] = {}
    if args.profile:
        for unit in profiles[args.profile]["units"]:
            if unit["span"]:
                units.setdefault(unit["span"], unit)
    names = args.names or list(units)
    unknown = [n for n in names if n not in registered]
    if unknown:
        print(f"error: not in the registry: {', '.join(unknown)}", file=sys.stderr)
        return 2
    print("\n".join(describe(n, registered[n], catalog, units.get(n)) for n in names), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
