"""Shared pytest configuration."""

import pytest


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False,
                     help="Run slow tests (model downloads, training)")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-slow"):
        skip = pytest.mark.skip(reason="Needs --run-slow flag")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip)
