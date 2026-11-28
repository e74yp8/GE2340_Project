#!/usr/bin/env python3
"""Backwards-compatible CLI wrapper delegating to ``data_pipeline.degreeworks``.

Examples
--------
    python fetch_degreeworksE.py --from-html saved_degreeworks.html
    python fetch_degreeworksE.py --from-text pasted_degreeworks.txt
    python fetch_degreeworksE.py --browser --output degreeworks_audit.json
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data_pipeline.degreeworks import (  # noqa: E402
    AIMS_LOGIN_URL,
    DEFAULT_DEBUG_PORT as DEBUG_PORT,
    DEFAULT_OUTPUT_FILE as OUTPUT_FILE,
    audit_to_custom_slots,
    audit_to_student_profile,
    capture_degreeworks_browser,
    cli_main,
    ingest_degreeworks,
    parse_courses_from_text,
    parse_degreeworks_html,
    parse_degreeworks_text,
)


def main(argv: list[str] | None = None) -> int:
    """Delegate CLI execution to ``data_pipeline.degreeworks.cli_main``."""
    return cli_main(argv)


__all__ = [
    "AIMS_LOGIN_URL",
    "DEBUG_PORT",
    "OUTPUT_FILE",
    "audit_to_custom_slots",
    "audit_to_student_profile",
    "capture_degreeworks_browser",
    "cli_main",
    "ingest_degreeworks",
    "main",
    "parse_courses_from_text",
    "parse_degreeworks_html",
    "parse_degreeworks_text",
]


if __name__ == "__main__":
    raise SystemExit(main())
