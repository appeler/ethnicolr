import io

import pandas as pd
import pytest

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
