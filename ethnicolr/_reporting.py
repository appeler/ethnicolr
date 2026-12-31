"""Shared crash and feedback reporting configuration powered by pratfall."""

from __future__ import annotations

from pratfall import Reporter

reporter = Reporter(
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
