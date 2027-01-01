"""Shared run state for the web UI.

One pipeline runs at a time, and the page polls this state over HTTP.
"""

import threading
import time

_lock = threading.Lock()

RUN_STATE = {
    "status": "idle",  # idle | running | done | error
    "log": [],
    "result": None,
    "error": None,
}


def reset():
    """Clear the previous run and mark a new one as running."""
    with _lock:
        RUN_STATE["status"] = "running"
        RUN_STATE["log"] = []
        RUN_STATE["result"] = None
        RUN_STATE["error"] = None


def log(msg: str):
    """Append a timestamped progress message."""
    with _lock:
        RUN_STATE["log"].append({"t": time.time(), "msg": msg})


def finish(result: str):
    """Mark the run as done and store its result."""
    with _lock:
        RUN_STATE["status"] = "done"
        RUN_STATE["result"] = result


def fail(err: str):
    """Mark the run as failed and store the error text."""
    with _lock:
        RUN_STATE["status"] = "error"
        RUN_STATE["error"] = err


def snapshot():
    """Return a copy of the current state."""
    with _lock:
        return {
            "status": RUN_STATE["status"],
            "log": list(RUN_STATE["log"]),
            "result": RUN_STATE["result"],
            "error": RUN_STATE["error"],
        }
