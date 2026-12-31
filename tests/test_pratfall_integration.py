import io
import json
import re
from collections import deque
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

import ethnicolr
import ethnicolr.api as api
from ethnicolr import _reporting, census_surname
from ethnicolr._reporting import reporter


@pytest.fixture(autouse=True)
def counter(monkeypatch, tmp_path):
    monkeypatch.delenv("ETHNICOLR_CRASH_REPORTING", raising=False)
    monkeypatch.setattr(_reporting, "_config_path", lambda: tmp_path / "consent.json")
    monkeypatch.setattr(_reporting, "_pending", deque(maxlen=1))
    monkeypatch.setattr(_reporting, "_ENDPOINT", "https://count.invalid/v1/ethnicolr")
    transport = MagicMock()
    transport.return_value.getresponse.return_value.status = 204
    monkeypatch.setattr(_reporting, "HTTPSConnection", transport)
    return transport


def test_user_input_error_does_not_emit_pratfall_report(monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(reporter, "_stream", buf)
    reporter.last_report = None
    reporter.clear_crumbs()

    df = pd.DataFrame({"surname": ["Smith", "Patel"]})
    with pytest.raises(ValueError, match=r"not found|missing|Column|column"):
        api.lookup_census_surname(df, "nonexistent_col")

    assert buf.getvalue() == ""
    assert reporter.last_report is None


def test_internal_error_emits_scrubbed_url_without_raw_names(monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(reporter, "_stream", buf)
    reporter.last_report = None
    reporter.clear_crumbs()

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated internal estimator failure")

    # Monkeypatch an internal estimator to simulate an unexpected library crash.
    monkeypatch.setattr(api, "_lookup_census_surname", _boom)
    monkeypatch.setattr(reporter, "only_internal_frames", False)

    df = pd.DataFrame({"surname": ["SecretVoterSurname", None]})
    with pytest.raises(RuntimeError, match="simulated internal estimator failure"):
        api.lookup_census_surname(df, "surname", year=2020)

    out = buf.getvalue()
    assert "[ethnicolr] Unexpected RuntimeError occurred." in out
    assert "https://github.com/appeler/ethnicolr/issues/new?" in out
    assert "SecretVoterSurname" not in out

    assert reporter.last_report is not None
    md = reporter.last_report.to_markdown()
    assert "SecretVoterSurname" not in md
    data_ctx = reporter.last_report.breadcrumbs[0]["context"]["data"]
    assert data_ctx["shape"] == [2, 1]
    assert data_ctx["na_counts"] == {"surname": 1}


def test_feedback_previews_recent_lookup_and_opens_unlabeled_issue(monkeypatch):
    reporter.clear_crumbs()
    preview = io.StringIO()
    opened = []
    monkeypatch.setattr(reporter, "_stream", preview)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("webbrowser.open", opened.append)

    def choose_open(prompt):
        assert "Every row was a miss." in preview.getvalue()
        assert not opened
        return "o"

    monkeypatch.setattr("builtins.input", choose_open)
    data = pd.DataFrame({"surname": ["SecretVoterSurname"]})
    ethnicolr.lookup_census_surname(data, "surname", year=2020)
    report = ethnicolr.feedback("Every row was a miss.")

    (url,) = opened
    draft = urlsplit(url)
    assert draft.scheme == "https"
    assert draft.netloc == "github.com"
    assert draft.path == "/appeler/ethnicolr/issues/new"
    params = parse_qs(draft.query, keep_blank_values=True)
    assert "labels" not in params
    assert "Every row was a miss." in params["body"][0]
    assert "lookup_census_surname" in params["body"][0]
    assert "SecretVoterSurname" not in params["body"][0]
    assert report.breadcrumbs[-1]["context"]["data"]["shape"] == [1, 1]


def _fail_lookup(monkeypatch):
    # Trigger a real AttributeError inside Ethnicolr with its frame filter on.
    monkeypatch.setattr(census_surname, "_load_census_surname_table", lambda year: None)
    with pytest.raises(AttributeError, match="reindex"):
        ethnicolr.lookup_census_surname(
            pd.DataFrame({"private_column": ["SecretSurname"]}), "private_column"
        )


def test_count_once_sends_exactly_the_preview_without_user_data(
    monkeypatch, counter, tmp_path
):
    assert ethnicolr.crash_reporting("once")["sent"] is None
    _fail_lookup(monkeypatch)
    status = ethnicolr.crash_reporting()
    assert status["mode"] == "off"
    assert status["destination"] == "https://count.invalid/v1/ethnicolr"
    assert status["preview"] == {
        "schema": 1,
        "version": reporter.version,
        "operation": "lookup_census_surname",
        "error": "AttributeError",
        "fingerprint": reporter.last_report.fingerprint,
    }
    assert re.fullmatch("[0-9a-f]{64}", status["preview"]["fingerprint"])
    counter.assert_not_called()
    assert ethnicolr.crash_reporting("once")["sent"] is True
    assert ethnicolr.crash_reporting("once")["sent"] is None
    counter.assert_called_once_with("count.invalid", timeout=1)
    request = counter.return_value.request
    request.assert_called_once()
    method, path, body, headers = request.call_args.args
    assert (method, path) == ("POST", "/v1/ethnicolr")
    assert headers == {"Content-Type": "application/json"}
    assert json.loads(body) == status["preview"]
    assert not list(tmp_path.iterdir())


def test_always_is_prospective_and_off_revokes(monkeypatch, counter, tmp_path):
    _fail_lookup(monkeypatch)
    assert ethnicolr.crash_reporting("always")["mode"] == "always"
    assert ethnicolr.crash_reporting()["source"] == "config"
    ethnicolr.feedback("private message", review=False)
    counter.assert_not_called()
    _fail_lookup(monkeypatch)
    counter.assert_called_once()
    assert ethnicolr.crash_reporting("once")["sent"] is None
    assert ethnicolr.crash_reporting("off")["mode"] == "off"
    assert not list(tmp_path.iterdir())
    _fail_lookup(monkeypatch)
    counter.assert_called_once()


@pytest.mark.parametrize(
    ("field", "replacement"),
    [("_ENDPOINT", "https://changed.invalid/v1"), ("_SCHEMA", 2)],
)
def test_consent_bound_to_schema_and_destination(
    monkeypatch, counter, field, replacement
):
    ethnicolr.crash_reporting("always")
    monkeypatch.setattr(_reporting, field, replacement)
    assert ethnicolr.crash_reporting()["mode"] == "off"
    _fail_lookup(monkeypatch)
    counter.assert_not_called()


def test_env_override_and_bad_config_fail_closed(monkeypatch, counter, tmp_path):
    path = tmp_path / "consent.json"
    path.write_text("bad json")
    assert ethnicolr.crash_reporting()["mode"] == "off"
    monkeypatch.setenv("ETHNICOLR_CRASH_REPORTING", "always")
    _fail_lookup(monkeypatch)
    counter.assert_called_once()
    assert path.read_text() == "bad json"
    monkeypatch.setenv("ETHNICOLR_CRASH_REPORTING", "off")
    assert ethnicolr.crash_reporting("always")["mode"] == "off"
    assert path.read_text() == "bad json"
    _fail_lookup(monkeypatch)
    assert ethnicolr.crash_reporting("once")["sent"] is None
    monkeypatch.setenv("ETHNICOLR_CRASH_REPORTING", "maybe")
    _fail_lookup(monkeypatch)
    counter.assert_called_once()
    with pytest.raises(ValueError, match="once"):
        ethnicolr.crash_reporting("maybe")


def test_post_failures_preserve_exception_and_never_redirect(monkeypatch, counter):
    _fail_lookup(monkeypatch)
    counter.return_value.getresponse.return_value.status = 307
    assert ethnicolr.crash_reporting("once")["sent"] is False
    assert ethnicolr.crash_reporting("once")["sent"] is None
    counter.return_value.request.assert_called_once()
    counter.return_value.close.assert_called_once()
    counter.side_effect = TimeoutError
    ethnicolr.crash_reporting("always")
    _fail_lookup(monkeypatch)
    assert counter.call_count == 2
    monkeypatch.setattr(_reporting, "_ENDPOINT", "http://count.invalid")
    _fail_lookup(monkeypatch)
    assert ethnicolr.crash_reporting("once")["sent"] is False
    assert counter.call_count == 2


def test_only_names_from_public_inference_api_are_allowed(monkeypatch):
    operations = {
        name for name in ethnicolr.__all__ if name.startswith(("estimate_", "lookup_"))
    }
    assert operations == _reporting._OPERATIONS
    monkeypatch.setattr(census_surname, "_load_census_surname_table", lambda year: None)
    monkeypatch.setattr(_reporting, "_ERRORS", set())
    with pytest.raises(AttributeError, match="reindex"), reporter.guard():
        census_surname.lookup_census_surname(
            pd.DataFrame({"surname": ["sensitive detail"]}), "surname"
        )
    preview = ethnicolr.crash_reporting()["preview"]
    assert preview["operation"] == "other"
    assert preview["error"] == "Other"
    assert "sensitive detail" not in json.dumps(preview)


def test_off_forgets_pending_and_private_version_is_never_sent(monkeypatch, counter):
    _fail_lookup(monkeypatch)
    assert ethnicolr.crash_reporting("off")["preview"] is None
    assert ethnicolr.crash_reporting("once")["sent"] is None
    monkeypatch.setattr(reporter, "version", "2.2.0+private")
    ethnicolr.crash_reporting("always")
    _fail_lookup(monkeypatch)
    counter.assert_not_called()


def test_only_the_latest_internal_crash_is_pending(monkeypatch, counter):
    monkeypatch.setattr(census_surname, "_load_census_surname_table", lambda year: None)
    with pytest.raises(AttributeError, match="reindex"), reporter.guard():
        census_surname.lookup_census_surname(
            pd.DataFrame({"surname": ["x"]}), "surname"
        )
    assert ethnicolr.crash_reporting()["preview"]["operation"] == "other"
    _fail_lookup(monkeypatch)
    preview = ethnicolr.crash_reporting()["preview"]
    preview["operation"] = "tampered"
    assert ethnicolr.crash_reporting("once")["sent"] is True
    body = json.loads(counter.return_value.request.call_args.args[2])
    assert body["operation"] == "lookup_census_surname"
    assert body["error"] == "AttributeError"
    assert ethnicolr.crash_reporting("once")["sent"] is None
    counter.assert_called_once()


def test_external_errors_and_user_input_do_not_count(monkeypatch, counter):
    ethnicolr.crash_reporting("always")
    data = pd.DataFrame({"surname": ["Smith"]})
    with pytest.raises(ValueError, match=r"column|Column"):
        ethnicolr.lookup_census_surname(data, "missing")

    def outside(*args, **kwargs):
        raise RuntimeError("external")

    monkeypatch.setattr(api, "_lookup_census_surname", outside)
    with pytest.raises(RuntimeError, match="external"):
        ethnicolr.lookup_census_surname(data, "surname")
    counter.assert_not_called()


def test_no_home_directory_does_not_break_lookup(monkeypatch, counter):
    data = pd.DataFrame({"surname": ["Smith", None]})
    expected = ethnicolr.lookup_census_surname(data, "surname")

    def no_home():
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr("pathlib.Path.home", no_home)
    actual = ethnicolr.lookup_census_surname(data, "surname")
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    counter.assert_not_called()
