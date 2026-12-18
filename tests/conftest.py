"""Temporary CI diagnostic: surface failing test names as annotations."""

FAILURES = []


def pytest_runtest_logreport(report):
    if report.failed:
        FAILURES.append((report.nodeid, report.longreprtext))


def pytest_collectreport(report):
    if report.failed:
        FAILURES.append((report.nodeid, report.longreprtext))


def pytest_terminal_summary(terminalreporter):
    for nodeid, text in FAILURES:
        last = text.strip().splitlines()[-1] if text.strip() else ""
        message = f"{nodeid} :: {last}".replace("%", "%25")
        terminalreporter.write_line(f"::error file=tests/conftest.py,line=1::{message[:400]}")
