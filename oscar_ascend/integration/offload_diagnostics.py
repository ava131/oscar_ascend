"""Host elapsed observations only; no device timing or synchronization."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import time
import os

context = ContextVar("oscar_transfer_context", default={})


@contextmanager
def phase(name, **fields):
    from .flight_recorder import record
    start = time.monotonic()
    success = False
    try:
        yield
        success = True
    finally:
        elapsed = time.monotonic()-start
        record("offload_phase", **{**context.get(), **fields}, phase=name,
               host_elapsed_s=elapsed, success=success)
        if os.environ.get('OSCAR_PROFILE_CONTROL'):
            from oscar_ascend.serving_profile import transfer_phase
            transfer_phase(name, elapsed, success)


def observed(name):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with phase(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate
