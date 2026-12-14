import logging
import time

from . import dispersions
from .mesh import Mesh2D
from .tpsc import Tpsc
from .tpscplus import TpscPlus

_FORMAT = "%(asctime)s - %(name)s - %(levelname)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _format_time(record: logging.LogRecord, datefmt: "str | None" = None) -> str:
    # centiseconds instead of the default 3-digit milliseconds
    return (f"{time.strftime(datefmt or _DATE_FORMAT, time.localtime(record.created))}"
            f".{int(record.msecs / 10):02d}")


# Warnings and errors are shown by default. Lower the level with
# enable_console_logging() to also see progress messages.
_handler = logging.StreamHandler()
_formatter = logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT)
_formatter.formatTime = _format_time
_handler.setFormatter(_formatter)
_pkg_logger = logging.getLogger(__name__)
_pkg_logger.addHandler(_handler)
_pkg_logger.setLevel(logging.WARNING)


def enable_console_logging(level: int = logging.INFO) -> None:
    """
    Set the minimum severity that the tpysc logger hierarchy displays on the
    console. Warnings and errors are always displayed by default, so this is
    mainly used to also see progress messages (``logging.INFO``). Convenient
    for interactive or notebook use. Safe to call more than once.

    :param level: Minimum severity to display.
    :type level: int
    """
    _pkg_logger.setLevel(level)
