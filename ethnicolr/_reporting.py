"""Shared crash and feedback reporting configuration powered by pratfall."""

from __future__ import annotations

import json
import os
import re
import sys
import traceback
from collections import deque
from contextlib import closing
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from pratfall import Reporter

if TYPE_CHECKING:
    from collections.abc import Callable

    from pratfall import CrashReport

_ENDPOINT = "https://ethnicolr-crashes.soodoku.workers.dev/v1/ethnicolr"
_SCHEMA = 1
_ENV = "ETHNICOLR_CRASH_REPORTING"
_OPERATIONS = {
    "estimate_census_full_name",
    "estimate_census_surname",
    "estimate_florida_voter_full_name",
    "estimate_florida_voter_surname",
    "estimate_north_carolina_voter_full_name",
    "estimate_voter_file_full_name",
    "estimate_wikipedia_full_name",
    "estimate_wikipedia_origin",
    "estimate_wikipedia_surname",
    "lookup_census_first_name",
    "lookup_census_surname",
}
_ERRORS = {
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "IndexError",
    "OSError",
    "RuntimeError",
}
_pending: deque[dict[str, str | int]] = deque(maxlen=1)


def _config_path() -> Path:
    return Path.home() / ".config" / "ethnicolr" / "crash-reporting.json"


def _consent() -> dict[str, str | int]:
    return {"destination": _ENDPOINT, "schema": _SCHEMA}


def _setting() -> tuple[str, str]:
    override = os.getenv(_ENV)
    if override is not None:
        return ("always" if override == "always" else "off", "environment")
    try:
        consent = json.loads(_config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError, RuntimeError):
        return "off", "default"
    if consent == _consent() and type(consent["schema"]) is int:
        return "always", "config"
    return "off", "default"


def _enable() -> None:
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replacement avoids partially written settings across processes.
    with NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete_on_close=False
    ) as temp:
        json.dump(_consent(), temp)
        temp.close()
        Path(temp.name).replace(path)


def _send(event: dict[str, str | int]) -> bool:
    # A single HTTPSConnection sends the five fields without redirects,
    # retries, a user agent or the ambient credentials of an SDK session.
    url = urlsplit(_ENDPOINT)
    if url.scheme != "https" or not url.hostname:
        return False
    try:
        with closing(HTTPSConnection(url.hostname, timeout=1)) as connection:
            connection.request(
                "POST",
                url.path,
                json.dumps(event).encode(),
                {"Content-Type": "application/json"},
            )
            return connection.getresponse().status == 204
    except (HTTPException, OSError):
        return False


def crash_reporting(mode: str | None = None) -> dict[str, object]:
    """Preview a pending crash or set consent with once, always or off.

    By default, show the destination, effective setting and last unsent
    crash in this process. A one-time send consumes that event even if the
    network fails. An environment override takes priority over saved consent.
    """
    sent = None
    if mode == "always":
        if _ENV not in os.environ and _ENDPOINT:
            _enable()
    elif mode == "off":
        _pending.clear()
        _config_path().unlink(missing_ok=True)
    elif mode not in (None, "once"):
        raise ValueError("Choose 'once', 'always' or 'off'.")
    setting, source = _setting()
    if mode == "once" and (source, setting) != ("environment", "off"):
        try:
            event = _pending.pop()
        except IndexError:
            pass
        else:
            sent = _send(event)
    try:
        preview = _pending[-1].copy()
    except IndexError:
        preview = None
    return {
        **_consent(),
        "mode": setting,
        "source": source,
        "preview": preview,
        "sent": sent,
    }


def _operation() -> str | None:
    # Recent calls can include concurrent operations. The active traceback
    # identifies the failing public call and the module that raised.
    exc = sys.exception()
    if exc is None:
        return None
    operation = "other"
    module = ""
    for frame, _ in traceback.walk_tb(exc.__traceback__):
        module = frame.f_globals.get("__name__", "")
        name = frame.f_code.co_name
        if module == "ethnicolr.api" and name in _OPERATIONS:
            operation = name
    # A user callback can live under an /ethnicolr/ checkout too.
    return operation if module.startswith("ethnicolr.") else None


class _Reporter(Reporter):
    def emit(self, report: CrashReport) -> None:
        """Keep GitHub drafts local and count only opted-in internal crashes."""
        super().emit(report)
        operation = _operation()
        if operation is None:
            return
        # A local build suffix can identify the user or their machine.
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", report.version):
            _pending.clear()
            return
        event: dict[str, str | int] = {
            "schema": _SCHEMA,
            "version": report.version,
            "operation": operation,
            "error": report.exc_type if report.exc_type in _ERRORS else "Other",
            "fingerprint": report.fingerprint,
        }
        if _setting()[0] == "always":
            _pending.clear()
            _send(event)
        else:
            _pending.append(event)


reporter = _Reporter(
    repo="appeler/ethnicolr",
    pkg="ethnicolr",
    deps=("pandas", "numpy", "pyarrow", "torch", "huggingface_hub", "click"),
    include_common_deps=False,
    ignore_exceptions=(
        KeyboardInterrupt,
        SystemExit,
        ValueError,
        KeyError,
        FileNotFoundError,
        TypeError,
    ),
    only_internal_frames=True,
)


def guard[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Preserve the inference signature across Pratfall's dual-use decorator."""
    return reporter.guard(fn)


def record_call(operation: str, data: object, **options: object) -> None:
    """Keep diagnostics optional even when profiling or path scrubbing fails."""
    try:
        reporter.crumb(operation, data=reporter.profile(data), **options)
    except Exception:
        # A missing home directory can break path scrubbing on batch workers.
        return
