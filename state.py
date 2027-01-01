"""Shared run-state for the web UI: one pipeline run at a time, polled over HTTP."""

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
    with _lock:
        RUN_STATE["status"] = "running"
        RUN_STATE["log"] = []
        RUN_STATE["result"] = None
        RUN_STATE["error"] = None


def log(msg: str):
    with _lock:
        RUN_STATE["log"].append({"t": time.time(), "msg": msg})


def finish(result: str):
    with _lock:
        RUN_STATE["status"] = "done"
        RUN_STATE["result"] = result


def fail(err: str):
    with _lock:
        RUN_STATE["status"] = "error"
        RUN_STATE["error"] = err


def snapshot():
    with _lock:
        return {
            "status": RUN_STATE["status"],
            "log": list(RUN_STATE["log"]),
            "result": RUN_STATE["result"],
            "error": RUN_STATE["error"],
        }
