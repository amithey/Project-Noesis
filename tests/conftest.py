"""Temporary CI diagnostic: surface failing test names as annotations."""

import sys


def _annotate(kind, nodeid, text):
    last = text.strip().splitlines()[-1] if text.strip() else ""
    message = f"{nodeid} :: {last}".replace("%", "%25").replace("\r", " ").replace("\n", " ")
    sys.__stdout__.write(f"::{kind}::{message[:400]}\n")
    sys.__stdout__.flush()


def pytest_runtest_logreport(report):
    if report.failed:
        _annotate("error", report.nodeid, report.longreprtext)


def pytest_collectreport(report):
    if report.failed:
        _annotate("error", report.nodeid, report.longreprtext)
