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

"""Shared by the scripts of this skill: the catalog, the profiles, file walking.

Usage:
    from semconv_lib import load_catalog, load_profiles

Imported by the other scripts in this directory; it has no command line of its own.
Standard library only; Python 3.9 or newer.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
CATALOG_PATH = SKILL_DIR / "references" / "semconv_catalog.json"
PROFILES_PATH = SKILL_DIR / "references" / "workload_profiles.json"

SKIP_DIRS = {
    ".git",
    ".hg",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    "build",
    "dist",
    "site-packages",
    ".tox",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
}
SHELL_SUFFIXES = {".sh", ".bash", ".sbatch", ".slurm"}

# A dotted lower-case name in one of the namespaces the registry holds span names for.
NAME_RE = re.compile(r"^(nv|rl|gym)\.[a-z0-9_]+(\.[a-z0-9_]+)*$")


def load_catalog(path: Path = CATALOG_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_profiles(path: Path = PROFILES_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def emitted_names(catalog: dict) -> dict[str, dict]:
    """Every registered span and event name, with its record and a ``kind``."""
    out = {name: dict(rec, kind="span") for name, rec in catalog["spans"].items()}
    out.update({name: dict(rec, kind="event") for name, rec in catalog["events"].items()})
    return out


def constants(catalog: dict) -> dict[str, str]:
    """Constant identifier → span or event name."""
    return {rec["constant"]: name for name, rec in emitted_names(catalog).items()}


def _walk(target: Path, wanted) -> list[Path]:
    if target.is_file():
        return [target] if wanted(target) else []
    found = []
    for path in sorted(target.rglob("*")):
        if any(part in SKIP_DIRS for part in path.relative_to(target).parts[:-1]):
            continue
        if path.is_file() and wanted(path):
            found.append(path)
    return found


def python_files(target: Path) -> list[Path]:
    """The ``*.py`` files under ``target``, skipping caches and virtualenvs."""
    return _walk(target, lambda p: p.suffix == ".py")


def shell_files(target: Path) -> list[Path]:
    """Launch scripts under ``target``: where the ``nv.dl.launch.*`` spans are emitted."""
    return _walk(target, lambda p: p.suffix in SHELL_SUFFIXES)


def relative(path: Path, target: Path) -> str:
    base = target if target.is_dir() else target.parent
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def variant_key(name: str) -> str | None:
    """A name with its second segment dropped: ``rl.grpo.step`` and ``rl.sc.step`` agree.

    The second segment of an ``rl.*`` name is the loop it was spelled for. Two names that
    differ only there bound the same unit of work in two loops.
    """
    parts = name.split(".")
    if len(parts) < 3:
        return None
    return ".".join([parts[0], *parts[2:]])


def stale_note(catalog: dict) -> str | None:
    """A warning when the installed Lens registers other span names than the catalog."""
    try:
        from nemo.lens.semconv import spans as _spans
    except Exception:
        return None
    installed = set(getattr(_spans, "ALL_SPANS", ()))
    if not installed:
        return None
    snapshot = set(catalog["spans"])
    if installed == snapshot:
        return None
    only_installed = sorted(installed - snapshot)
    only_snapshot = sorted(snapshot - installed)
    return (
        "the installed nemo-lens registers other span names than this skill's catalog "
        f"(only installed: {only_installed or 'none'}; only in the catalog: "
        f"{only_snapshot or 'none'}). Run build_catalog.py and repeat."
    )
