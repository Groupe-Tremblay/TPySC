import logging

import pytest

from tpysc._log import warn_once


def test_warn_once_reports_only_the_first_call(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("tpysc.test_warn_once")
    with caplog.at_level(logging.WARNING, logger=logger.name):
        for _ in range(3):
            warn_once(logger, "repeated message")
        warn_once(logger, "different message")

    assert [r.getMessage() for r in caplog.records] == ["repeated message", "different message"]


def test_warnings_are_visible_by_default_and_info_is_not() -> None:
    assert logging.getLogger("tpysc").getEffectiveLevel() == logging.WARNING
