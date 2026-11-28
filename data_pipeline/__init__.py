"""CityU timetable data pipeline: Master Class Schedule (CRN) & DegreeWorks ingestion."""

from __future__ import annotations

from typing import Any

from .crn_scraper import (
    BASE_URL,
    BWCKSCHD_DETAIL_URL,
    BWCKSCHD_SEARCH_URL,
    BWCKSCHD_TERM_URL,
    COOKIE_ENV_VAR,
    DAY_MAP,
    DEFAULT_CACHE_ROOT,
    DEFAULT_CATALOG_PATH,
    DEFAULT_SOURCE,
    DEFAULT_TERM,
    DISP_ONE_SECTION_URL,
    FALLBACK_SUBJECTS,
    GET_CRSE_URL,
    build_catalog_from_html,
    build_catalog_payload,
    check_catalog_status,
    extract_detail_course_metadata,
    is_banweb_session_expired,
    parse_detail_html,
    parse_html_directory,
    parse_overview_html,
    parse_time_range,
    resolve_banweb_cookie,
    scrape_catalog,
    term_to_semester_label,
    validate_catalog_data,
)

__all__ = [
    "BASE_URL",
    "BWCKSCHD_DETAIL_URL",
    "BWCKSCHD_SEARCH_URL",
    "BWCKSCHD_TERM_URL",
    "COOKIE_ENV_VAR",
    "DAY_MAP",
    "DEFAULT_CACHE_ROOT",
    "DEFAULT_CATALOG_PATH",
    "DEFAULT_SOURCE",
    "DEFAULT_TERM",
    "DISP_ONE_SECTION_URL",
    "FALLBACK_SUBJECTS",
    "GET_CRSE_URL",
    "build_catalog_from_html",
    "build_catalog_payload",
    "check_catalog_status",
    "extract_detail_course_metadata",
    "is_banweb_session_expired",
    "parse_detail_html",
    "parse_html_directory",
    "parse_overview_html",
    "parse_time_range",
    "resolve_banweb_cookie",
    "scrape_catalog",
    "term_to_semester_label",
    "validate_catalog_data",
]


def __getattr__(name: str) -> Any:
    """Lazily forward optional DegreeWorks exports without import-time coupling."""
    import importlib

    if name == "degreeworks":
        return importlib.import_module(f"{__name__}.degreeworks")
    try:
        mod = importlib.import_module(f"{__name__}.degreeworks")
        if hasattr(mod, name):
            return getattr(mod, name)
    except ImportError:
        pass
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
