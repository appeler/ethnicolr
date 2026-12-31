"""Name-pattern estimates of race, ethnicity, and national origin."""

from __future__ import annotations

from ._reporting import crash_reporting
from ._reporting import reporter as _reporter
from .api import (
    estimate_census_full_name,
    estimate_census_surname,
    estimate_florida_voter_full_name,
    estimate_florida_voter_surname,
    estimate_north_carolina_voter_full_name,
    estimate_voter_file_full_name,
    estimate_wikipedia_full_name,
    estimate_wikipedia_origin,
    estimate_wikipedia_surname,
    lookup_census_first_name,
    lookup_census_surname,
)

feedback = _reporter.feedback

__all__ = [
    "crash_reporting",
    "estimate_census_full_name",
    "estimate_census_surname",
    "estimate_florida_voter_full_name",
    "estimate_florida_voter_surname",
    "estimate_north_carolina_voter_full_name",
    "estimate_voter_file_full_name",
    "estimate_wikipedia_full_name",
    "estimate_wikipedia_origin",
    "estimate_wikipedia_surname",
    "feedback",
    "lookup_census_first_name",
    "lookup_census_surname",
]
