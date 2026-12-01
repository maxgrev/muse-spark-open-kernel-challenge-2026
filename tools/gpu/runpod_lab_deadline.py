"""Off-pod startup stop deadline; foreground process for a detached launcher.

This is a fallback, not a replacement for the reviewed on-pod guard or its
live stop trial. The launcher supplies the newly created pod's exact ID and
UTC expiry. The child converts it once to its own monotonic clock. Evidence
is public, owner-only and never read back:
deleting or corrupting it cannot extend the in-memory deadline. Credentials
are read only by runpod_control.api in a bounded worker after expiry.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys
import time

import runpod_control as control

from lab_target import EXTERNAL_STOP_SECONDS
MAX_SECONDS = EXTERNAL_STOP_SECONDS
API_SECONDS = 10
STOP_ATTEMPTS = 6
RETRY_SECONDS = 2
POD_ID = re.compile(r"[A-Za-z0-9]{1,64}\Z")
STOP_QUERY = "mutation($id:String!){podStop(input:{podId:$id}){id desiredStatus}}"
STATUS_QUERY = "query($id:String!){pod(input:{podId:$id}){id desiredStatus runtime {uptimeInSeconds}}}"
RESULTS = frozenset(("acknowledged", "stopped", "identity_mismatch", "bad_response",
                     "not_exited", "running_or_unknown", "missing_pod", "api_error",
                     "timeout", "worker_error"))


class Refused(Exception):
    """Only fixed public messages may be raised through this class."""


def validate_target(pod_id):
    if not isinstance(pod_id, str) or not POD_ID.fullmatch(pod_id):
        raise Refused("Pod ID must contain one to 64 ASCII letters or digits.")


def resolve_deadline(seconds, deadline_monotonic, now):
    if (seconds is None) == (deadline_monotonic is None):
        raise Refused("Supply exactly one deadline option.")
    if seconds is not None:
        if not math.isfinite(seconds) or not 0 <= seconds <= MAX_SECONDS:
            raise Refused(f"Seconds must be finite and between zero and {MAX_SECONDS}.")
        return now + seconds
    if (not math.isfinite(deadline_monotonic) or deadline_monotonic < 0 or
            deadline_monotonic > now + MAX_SECONDS):
        raise Refused(f"Monotonic deadline must be finite, nonnegative and at most {MAX_SECONDS} seconds ahead.")
    # An already-expired creation deadline requests an immediate stop.
    return deadline_monotonic


def resolve_epoch_deadline(deadline_epoch, wall_now, monotonic_now):
    if not math.isfinite(deadline_epoch):
        raise Refused("Epoch deadline must be finite.")
    remaining = deadline_epoch - wall_now
    if remaining > MAX_SECONDS:
        raise Refused(f"Epoch deadline must be at most {MAX_SECONDS} seconds ahead.")
    # Clock origins may differ between processes. After this conversion, wall
    # clock changes cannot extend this process's in-memory deadline.
    return monotonic_now + max(0.0, remaining)


def classify_response(operation, pod_id, data):
    if not isinstance(data, dict):
        return "bad_response"
    field = "podStop" if operation == "stop" else "pod"
    pod = data.get(field)
    if operation == "status" and field in data and pod is None:
        return "missing_pod"
    if not isinstance(pod, dict):
        return "bad_response"
    if pod.get("id") != pod_id:
        return "identity_mismatch"
    if operation == "stop":
        return "acknowledged" if pod.get("desiredStatus") == "EXITED" else "not_exited"
    if pod.get("desiredStatus") == "EXITED" and "runtime" in pod and pod["runtime"] is None:
        return "stopped"
    return "running_or_unknown"


def _api_worker(connection, operation, pod_id):
    """Return a fixed classification, never provider text or a credential."""
    try:
        query = STOP_QUERY if operation == "stop" else STATUS_QUERY
        result = classify_response(operation, pod_id, control.api(query, {"id": pod_id}))
    except Exception:
        result = "api_error"
    try:
        connection.send(result)
    except (OSError, EOFError):
        pass
    finally:
        connection.close()


def bounded_api(operation, pod_id):
    """Bound API/DNS work by a worker lifetime; no key enters this process."""
    if operation not in ("stop", "status"):
        raise Refused("Unsupported timer operation.")
    validate_target(pod_id)
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    worker = context.Process(target=_api_worker, args=(send, operation, pod_id), daemon=True)
    started = False
    deadline = time.monotonic() + API_SECONDS
    try:
        worker.start()
        started = True
        send.close()
        if not receive.poll(max(0.0, deadline - time.monotonic())):
            return "timeout"
        result = receive.recv()
        return result if isinstance(result, str) and result in RESULTS else "worker_error"
    except (OSError, EOFError, ValueError):
        return "worker_error"
    finally:
        send.close()
        receive.close()
        if started:
            worker.join(timeout=0)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=1)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=1)


def reserve_evidence(path, state):
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(state, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_evidence(path, state):
    temporary = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    try:
        reserve_evidence(temporary, state)
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def run(pod_id, deadline, evidence, deadline_epoch=None):
    validate_target(pod_id)
    now = time.monotonic()
    # Repeat bounds in the execution entry point, not only CLI parsing.
    resolve_deadline(None, deadline, now)
    evidence = Path(evidence).absolute()
    state = dict(state="armed", pod_id=pod_id, pid=os.getpid(),
        deadline_monotonic=deadline, started_monotonic=now,
        deadline_utc=(datetime.fromtimestamp(deadline_epoch, timezone.utc) if deadline_epoch is not None
            else datetime.now(timezone.utc) + timedelta(seconds=max(0, deadline - now))).isoformat(),
        verification="external-startup-fallback-not-onpod-stop-proof",
        provider_stop_tested=False, stop_acknowledged=False, runtime_verified=False,
        stop_attempts=0, api_timeout_seconds=API_SECONDS)
    if deadline_epoch is not None:
        state["deadline_epoch"] = deadline_epoch
    try:
        reserve_evidence(evidence, state)
    except OSError:
        raise Refused("Cannot reserve fresh owner-only timer evidence.") from None

    def record():
        try:
            write_evidence(evidence, state)
        except OSError:
            # A missing directory, corrupt file or full disk cannot veto stop.
            pass

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(1.0, remaining))
    for attempt in range(1, STOP_ATTEMPTS + 1):
        state.update(state="stop-request-started", stop_attempts=attempt)
        record()
        stop = bounded_api("stop", pod_id)
        state["last_stop_result"] = stop
        state["stop_acknowledged"] = state["stop_acknowledged"] or stop == "acknowledged"
        state["state"] = "stop-acknowledged" if state["stop_acknowledged"] else "stop-unacknowledged"
        record()
        status = bounded_api("status", pod_id)
        state["last_status_result"] = status
        # Status checks the exact target and requires an explicit null runtime.
        # It remains authoritative when a mutation reply times out or a second
        # guard already stopped the pod. Keep acknowledgement as separate evidence.
        if status == "stopped":
            state.update(state="stop-confirmed", runtime_verified=True,
                         confirmed_at_utc=datetime.now(timezone.utc).isoformat())
            record()
            return 0
        record()
        if attempt < STOP_ATTEMPTS:
            time.sleep(RETRY_SECONDS)
    state["state"] = "stop-unconfirmed"
    record()
    return 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pod-id", required=True)
    deadline = parser.add_mutually_exclusive_group(required=True)
    deadline.add_argument("--seconds", type=float)
    deadline.add_argument("--deadline-monotonic", type=float)
    deadline.add_argument("--deadline-epoch", type=float)
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        validate_target(args.pod_id)
        if args.deadline_epoch is not None:
            now = time.monotonic()
            hard = resolve_epoch_deadline(args.deadline_epoch, time.time(), now)
            return run(args.pod_id, hard, args.evidence, deadline_epoch=args.deadline_epoch)
        hard = resolve_deadline(args.seconds, args.deadline_monotonic, time.monotonic())
        return run(args.pod_id, hard, args.evidence)
    except Refused as error:
        print(json.dumps(dict(state="refused", reason=str(error))), file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError):
        print('{"state":"refused","reason":"Local timer failure; details withheld."}', file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

