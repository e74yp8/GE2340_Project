"""Unified CLI for CityU data pipeline (`python -m data_pipeline <subcommand>`).

Subcommands:
  crn          Scrape or parse CityU Master Class Schedule (CRN) HTML into JSON.
  degreeworks  Parse and anonymize CityU DegreeWorks audits (delegates lazily to
               `data_pipeline.degreeworks`).
  validate     Validate a catalog JSON file and print schema/status summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .crn_scraper import (
    DEFAULT_CATALOG_PATH,
    check_catalog_status,
    main as crn_main,
)


def _run_validate(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m data_pipeline validate",
        description="Validate a CityU CRN catalog JSON file against the solver schema.",
    )
    parser.add_argument(
        "--catalog",
        "-c",
        default=str(DEFAULT_CATALOG_PATH),
        help=f"Path to catalog JSON file (default: {DEFAULT_CATALOG_PATH}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output machine-readable JSON status report.",
    )
    args = parser.parse_args(argv)

    status = check_catalog_status(args.catalog)
    if args.as_json:
        print(json.dumps(status, indent=2, ensure_ascii=False))
    else:
        state = "VALID" if status["valid"] else "INVALID"
        print(f"Catalog Status: {state}")
        print(f"  Path:     {status['path']}")
        print(f"  Exists:   {status['exists']}")
        if status["exists"]:
            print(f"  Term:     {status['term']} ({status['semester']})")
            print(
                f"  Courses:  {status['total_courses']} "
                f"({status['courses_with_sections']} with sections)"
            )
            print(
                f"  Sections: {status['total_sections']} "
                f"({status['total_meetings']} meetings)"
            )
            print(f"  Subjects: {status['subject_count']}")
        if status["warnings"]:
            print(f"  Warnings ({len(status['warnings'])}):")
            for w in status["warnings"][:10]:
                print(f"    - {w}")
        if status["errors"]:
            print(f"  Errors ({len(status['errors'])}):")
            for e in status["errors"][:20]:
                print(f"    - {e}")

    return 0 if status["valid"] else 1


def _run_degreeworks(argv: list[str]) -> int:
    try:
        from . import degreeworks
    except ImportError as exc:
        print(
            f"Error: data_pipeline.degreeworks module is not available: {exc}",
            file=sys.stderr,
        )
        return 1

    entry: Any = (
        getattr(degreeworks, "cli_main", None)
        or getattr(degreeworks, "main", None)
        or getattr(degreeworks, "cli", None)
    )
    if entry is None:
        print(
            "Error: data_pipeline.degreeworks does not expose a `main(argv)` CLI entrypoint.",
            file=sys.stderr,
        )
        return 1

    try:
        rc = entry(argv)
    except TypeError:
        # Support a zero-arg main() that reads sys.argv
        old_argv = sys.argv
        try:
            sys.argv = ["python -m data_pipeline degreeworks", *argv]
            rc = entry()
        finally:
            sys.argv = old_argv

    return int(rc) if isinstance(rc, int) else 0


def _print_top_help() -> None:
    print(
        "usage: python -m data_pipeline <command> [options]\n\n"
        "CityU Timetable Data Pipeline CLI\n\n"
        "commands:\n"
        "  crn          Scrape or parse Banweb Master Class Schedule HTML into catalog JSON\n"
        "  degreeworks  Parse and anonymize CityU DegreeWorks audit into solver slots\n"
        "  validate     Validate a CRN catalog JSON file against the solver schema\n\n"
        "Run `python -m data_pipeline <command> --help` for command-specific options."
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        _print_top_help()
        return 0

    cmd, rest = args[0], args[1:]
    if cmd == "crn":
        return crn_main(rest)
    if cmd == "degreeworks":
        return _run_degreeworks(rest)
    if cmd == "validate":
        return _run_validate(rest)

    print(f"Unknown command: {cmd!r}\n", file=sys.stderr)
    _print_top_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
