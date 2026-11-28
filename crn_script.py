#!/usr/bin/env python3
"""Backwards-compatible CLI wrapper around `data_pipeline.crn_scraper`.

Prefer running:
    python3 -m data_pipeline crn --help
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data_pipeline.crn_scraper import (  # noqa: E402
    BASE_URL,
    COOKIE_ENV_VAR,
    DAY_MAP,
    DEFAULT_CATALOG_PATH as OUTPUT_JSON,
    DEFAULT_TERM as TERM_CODE,
    FALLBACK_SUBJECTS,
    GET_CRSE_URL,
    build_catalog_from_html,
    check_catalog_status,
    main,
    parse_detail_html,
    parse_detail_html as parse_detail_page,
    parse_html_directory,
    parse_overview_html,
    parse_overview_html as parse_overview_courses,
    parse_time_range,
    resolve_banweb_cookie,
    scrape_catalog,
    validate_catalog_data,
)

__all__ = [
    "BASE_URL",
    "COOKIE_ENV_VAR",
    "DAY_MAP",
    "FALLBACK_SUBJECTS",
    "GET_CRSE_URL",
    "OUTPUT_JSON",
    "TERM_CODE",
    "build_catalog_from_html",
    "check_catalog_status",
    "main",
    "parse_detail_html",
    "parse_detail_page",
    "parse_html_directory",
    "parse_overview_courses",
    "parse_overview_html",
    "parse_time_range",
    "resolve_banweb_cookie",
    "scrape_catalog",
    "validate_catalog_data",
]


if __name__ == "__main__":
    raise SystemExit(main())
