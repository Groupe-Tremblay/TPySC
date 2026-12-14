import logging

_seen: set[tuple[str, str]] = set()


def warn_once(logger: logging.Logger, message: str) -> None:
    """
    Log a warning the first time a given message is emitted by a given logger
    during the lifetime of the process, and stay silent afterwards.

    :param logger: Logger that emits the warning.
    :type logger: logging.Logger
    :param message: Warning text. Identical messages from the same logger are
        only reported once.
    :type message: str
    """
    key = (logger.name, message)
    if key not in _seen:
        _seen.add(key)
        logger.warning(message)
