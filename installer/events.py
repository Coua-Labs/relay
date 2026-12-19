"""Runtime events shared by the terminal and graphical launcher."""

from contextlib import contextmanager
from contextvars import ContextVar
import time


class Cancelled(Exception):
    pass


_reporter = ContextVar("reporter", default=None)
_stop = ContextVar("stop", default=None)


@contextmanager
def capture(reporter, stop):
    report_token = _reporter.set(reporter)
    stop_token = _stop.set(stop)
    try:
        yield
    finally:
        _stop.reset(stop_token)
        _reporter.reset(report_token)


def emit(message=None, **fields):
    reporter = _reporter.get()
    if reporter:
        reporter(message, **fields)
    elif message:
        print(message, flush=True)


def graphical():
    return _reporter.get() is not None


def cancelled():
    stop = _stop.get()
    return bool(stop and stop.is_set())


def check_cancel():
    if cancelled():
        raise Cancelled


def interruptible_wait(seconds):
    stop = _stop.get()
    if stop is None:
        time.sleep(seconds)
    elif stop.wait(seconds):
        raise Cancelled
