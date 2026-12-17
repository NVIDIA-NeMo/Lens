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

"""Write the telemetry shim for one package from ``assets/telemetry_shim.py``.

Usage:
    python3 render_shim.py --namespace <NAMESPACE> --env-prefix <ENV_PREFIX> --out <SHIM_PATH>
        [--service-name <SERVICE_NAME>] [--force]

Fills the names into the template and writes the result to ``<SHIM_PATH>``. Refuses
to overwrite an existing file unless ``--force`` is given, so a shim that already has
package-specific helpers is not lost. Prints the path it wrote.

Exit status: 0 written, 2 bad arguments, 3 the file exists and ``--force`` was not given.
Standard library only; Python 3.9 or newer.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent.parent / "assets" / "telemetry_shim.py"
NAMESPACE_RE = re.compile(r"^[a-z][a-z0-9_]*$")
ENV_PREFIX_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
SERVICE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# What Lens's example trainers export; a launch script exports nv.dl.launch.
TRAINING_SERVICE_NAME = "nv.dl.training"


def render(namespace: str, env_prefix: str, service_name: str = TRAINING_SERVICE_NAME) -> str:
    """The shim source for ``namespace``, ``env_prefix`` and ``service_name``."""
    if not NAMESPACE_RE.match(namespace):
        raise ValueError(f"namespace {namespace!r} must match {NAMESPACE_RE.pattern}")
    if not ENV_PREFIX_RE.match(env_prefix):
        raise ValueError(f"env prefix {env_prefix!r} must match {ENV_PREFIX_RE.pattern}")
    if not SERVICE_NAME_RE.match(service_name):
        raise ValueError(f"service name {service_name!r} must match {SERVICE_NAME_RE.pattern}")
    text = TEMPLATE.read_text(encoding="utf-8")
    return (
        text.replace("__NAMESPACE__", namespace)
        .replace("__ENV_PREFIX__", env_prefix)
        .replace("__SERVICE_NAME__", service_name)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--namespace", required=True, help="span-group namespace, e.g. mytrainer")
    parser.add_argument("--env-prefix", required=True, help="env var prefix, e.g. MYTRAINER_OTEL")
    parser.add_argument(
        "--service-name",
        default=TRAINING_SERVICE_NAME,
        help=f"service.name the process exports (default {TRAINING_SERVICE_NAME})",
    )
    parser.add_argument("--out", required=True, type=Path, help="path of the shim to write")
    parser.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = parser.parse_args(argv)
    try:
        text = render(args.namespace, args.env_prefix, args.service_name)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.out.exists() and not args.force:
        print(f"refusing to overwrite existing {args.out} (pass --force)", file=sys.stderr)
        return 3
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
