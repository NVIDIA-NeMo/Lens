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

"""Rebuild ``references/semconv_catalog.json`` from the Lens semconv model.

Usage:
    python3 build_catalog.py [--model-dir <MODEL_DIR>] [--out <CATALOG_PATH>] [--check]

The catalog is a snapshot of the registry (``src/nemo/lens/semconv/model/*.yaml``): every
span and event with its constant, brief, note, attribute references and bucket, and
every attribute with its constant and brief. The other scripts of this skill read the
snapshot, so they need only the standard library.

``--model-dir`` defaults to the model of the Lens checkout this skill sits in, else to
the model shipped inside the installed ``nemo-lens`` package. ``--check`` writes nothing
and exits 1 when the snapshot on disk differs from the model.

The ``generated_on`` date changes only when the content does, so a rerun on an
unchanged model leaves the file byte-identical.

Exit status: 0 written or up to date, 1 ``--check`` found a difference, 2 bad arguments
or no model found.
Needs PyYAML (the only script of this skill that does); Python 3.9 or newer.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
CATALOG_PATH = SKILL_DIR / "references" / "semconv_catalog.json"
SCHEMA_VERSION = 1


def default_model_dir() -> Path | None:
    """The model next to this skill in a Lens checkout, else the installed package's."""
    in_repo = SKILL_DIR.parent.parent / "src" / "nemo" / "lens" / "semconv" / "model"
    if in_repo.is_dir():
        return in_repo
    try:
        spec = importlib.util.find_spec("nemo.lens.semconv")
    except (ImportError, ValueError):
        spec = None
    if spec and spec.origin:
        installed = Path(spec.origin).parent / "model"
        if installed.is_dir():
            return installed
    return None


def _requirement(level: object) -> tuple[str, str | None]:
    """``requirement_level`` as (kind, condition); weaver's default is ``recommended``."""
    if level is None:
        return "recommended", None
    if isinstance(level, dict):
        ((kind, condition),) = level.items()
        return kind, " ".join(str(condition).split())
    return str(level), None


def _text(value: object) -> str:
    return " ".join(str(value).split()) if value else ""


def build(model_dir: Path) -> dict:
    """The catalog for the registry in ``model_dir``, without the ``generated_on`` date."""
    import yaml

    files = sorted(p for p in model_dir.glob("*.yaml") if p.name != "manifest.yaml")
    digest = hashlib.sha256()
    attributes: dict[str, dict] = {}
    spans: dict[str, dict] = {}
    events: dict[str, dict] = {}
    for path in files:
        raw = path.read_bytes()
        digest.update(path.name.encode() + b"\0" + raw + b"\0")
        doc = yaml.safe_load(raw) or {}
        for group in doc.get("groups", []):
            kind = group.get("type")
            if kind == "attribute_group":
                for attr in group.get("attributes", []):
                    if "id" not in attr:
                        continue
                    attributes[attr["id"]] = {
                        "constant": attr.get("annotations", {}).get("constant"),
                        "type": attr["type"] if isinstance(attr.get("type"), str) else "enum",
                        "brief": _text(attr.get("brief")),
                        "source": path.name,
                    }
            elif kind in ("span", "event"):
                prefix = f"{kind}."
                name = group["id"][len(prefix) :] if group["id"].startswith(prefix) else group["id"]
                if kind == "event":
                    name = group.get("name", name)
                refs = []
                for attr in group.get("attributes", []):
                    requirement, condition = _requirement(attr.get("requirement_level"))
                    ref = {"name": attr.get("ref") or attr.get("id"), "requirement": requirement}
                    if condition:
                        ref["condition"] = condition
                    refs.append(ref)
                record = {
                    "constant": group.get("annotations", {}).get("constant"),
                    "source": path.name,
                    "brief": _text(group.get("brief")),
                    "note": _text(group.get("note")),
                    "attributes": refs,
                }
                if kind == "span":
                    record["bucket"] = group.get("annotations", {}).get("bucket")
                    spans[name] = record
                else:
                    events[name] = record
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "skills/lens-instrument-semconv/scripts/build_catalog.py",
        "model_files": [p.name for p in files],
        "model_sha256": digest.hexdigest(),
        "spans": dict(sorted(spans.items())),
        "events": dict(sorted(events.items())),
        "attributes": dict(sorted(attributes.items())),
    }


def render(catalog: dict, previous: dict | None) -> str:
    """JSON text; keeps the previous date when nothing else changed."""
    today = datetime.date.today().isoformat()
    if previous is not None:
        old = dict(previous)
        old_date = old.pop("generated_on", today)
        if old == catalog:
            today = old_date
    ordered = {"schema_version": catalog["schema_version"], "generated_on": today}
    ordered.update((k, v) for k, v in catalog.items() if k != "schema_version")
    return json.dumps(ordered, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, help="directory holding the registry *.yaml")
    parser.add_argument("--out", type=Path, default=CATALOG_PATH, help="catalog file to write")
    parser.add_argument("--check", action="store_true", help="write nothing; exit 1 if stale")
    args = parser.parse_args(argv)

    model_dir = args.model_dir or default_model_dir()
    if model_dir is None or not model_dir.is_dir():
        print("error: no semconv model found; pass --model-dir", file=sys.stderr)
        return 2
    try:
        catalog = build(model_dir)
    except ModuleNotFoundError as exc:
        print(
            f"error: {exc.name} is not installed; run: python3 -m pip install pyyaml",
            file=sys.stderr,
        )
        return 2

    previous = None
    if args.out.exists():
        try:
            previous = json.loads(args.out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = None
    text = render(catalog, previous)
    counts = f"{len(catalog['spans'])} spans, {len(catalog['events'])} events, {len(catalog['attributes'])} attributes"
    current = args.out.read_text(encoding="utf-8") if args.out.exists() else None
    if args.check:
        if current == text:
            print(f"up to date: {args.out} ({counts})")
            return 0
        print(f"stale: {args.out} differs from the model in {model_dir}", file=sys.stderr)
        return 1
    if current == text:
        print(f"up to date: {args.out} ({counts})")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out} ({counts})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
