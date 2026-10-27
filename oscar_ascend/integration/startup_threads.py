# Archive #84/#166: never enlarge the parent's pre-fork pool; change threads
# only inside worker initialization calls and restore even when startup fails.
"""Startup-only CPU parallelism; no hook on request execution."""
from contextlib import contextmanager
from contextvars import ContextVar
import os

_serving_threads = ContextVar("oscar_serving_threads", default=None)


@contextmanager
def startup_threads(phase):
    value = os.environ.get("OSCAR_STARTUP_CPU_THREADS")
    if value is None:
        yield
        return
    threads = int(value)
    if threads < 1:
        raise ValueError("OSCAR_STARTUP_CPU_THREADS must be positive")
    import torch
    previous = torch.get_num_threads()
    token = _serving_threads.set(previous)
    try:
        torch.set_num_threads(threads)
        print(f"[oscar] CPU_THREADS pid={os.getpid()} phase={phase} "
              f"startup={threads} restore={previous}", flush=True)
        yield
    finally:
        try:
            torch.set_num_threads(previous)
        finally:
            _serving_threads.reset(token)


def wrap_startup(original):
    def wrapped(*args, **kwargs):
        with startup_threads(original.__name__):
            return original(*args, **kwargs)
    return wrapped


@contextmanager
def graph_serving_threads():
    """Dynamo guards num_threads: compile/capture with the request-time value."""
    serving = _serving_threads.get()
    if serving is None:
        yield
        return
    import torch
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(serving)
        yield
    finally:
        torch.set_num_threads(previous)


def wrap_graph_startup(original):
    def wrapped(*args, **kwargs):
        with graph_serving_threads():
            return original(*args, **kwargs)
    return wrapped
