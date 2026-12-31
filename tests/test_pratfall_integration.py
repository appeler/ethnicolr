import io
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

import ethnicolr
import ethnicolr.api as api
from ethnicolr._reporting import reporter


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
