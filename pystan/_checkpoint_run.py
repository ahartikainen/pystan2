"""Blockwise explicit inference with a transactional, resumable local journal."""

import hashlib
import json
import os
import shutil
import tempfile
from concurrent.futures import Future
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, RLock, Thread, current_thread
from time import monotonic

import numpy as np
from filelock import FileLock

from . import _checkpoint, _draw_segments
from ._checkpoint_progress import (
    _METHOD,
    CheckpointTrace,
    _event,
    _observe,
    _sampling_traces,
    _state_traces,
    _states,
    _task_id,
)
from ._checkpoint_retention import (
    CheckpointStorage,
    _is_retired,
    _load_policy,
    _mark_retired,
    _policy,
    _save_policy,
)
from ._continuation import batch_group, snapshot_cursor, supports_batch
from ._evaluation_trace import EvaluationTrace, _limit
from ._optimizer_state import load_checkpoint
from ._result_io import _SCHEMA, _decode, _encode, _from_result_manifest, _result_manifest
from ._sampler_state import _warmup_tree
from ._stream import allocate_draws, complete_draws
from ._verification import Verification
from .model import _int, _real

_METHODS = {
    "sample": "samplers",
    "mcmc": "samplers",
    "sampler": "sampler",
    "samplers": "samplers",
    "optimize": "optimizer",
    "optimizer": "optimizer",
    "vi": "variational_session",
    "variational": "variational_session",
    "pathfinder": "pathfinder_session",
    "pathfinders": "pathfinders",
}
_SAMPLERS = {"sampler", "sampler_collection"}
_KINDS = _SAMPLERS | {"optimizer", "variational", "pathfinder", "pathfinder_collection"}
_SCHEMA_RUN = 1
_TRACE_SCHEMA_RUN = 2
_EVALUATION_SCHEMA_RUN = 3
_LEAPFROG_SCHEMA_RUN = 4
_MC_SCHEMA_RUN = 5
_MULTI_LEAPFROG_SCHEMA_RUN = 6
_SEARCH_SCHEMA_RUN = 7
_MULTI_SEARCH_SCHEMA_RUN = 8
_STEPSIZE_SCHEMA_RUN = 9
_COMPACT_SCHEMA_RUN = 10
_COMPACT_EVALUATION_SCHEMA_RUN = 11
_COMPACT_SCHEMAS = {_COMPACT_SCHEMA_RUN, _COMPACT_EVALUATION_SCHEMA_RUN}
_DYNAMIC_FIELDS = {"messages", "provenance", "fields", "adaptation"}
_BASE_FIELDS = {
    "version",
    "type",
    "layout",
    "method",
    "seed",
    "data",
    "model_code",
    "model_name",
    "warmup",
    "chain_ids",
    "pars",
}
_STEPSIZE_PHASE = "stepsize_search"
_LEAPFROG_PHASES = {"leapfrog", "warmup_leapfrog"}
_MC_PHASES = {"mc_advance", "mc_adapt"}
_SEARCH_PHASE = "evaluation_advance"
_SEARCH_KINDS = {"optimizer", "pathfinder", "pathfinder_collection"}
_PARTIAL_PHASES = _LEAPFROG_PHASES | _MC_PHASES | {_SEARCH_PHASE, _STEPSIZE_PHASE}


def _in_flight(snapshot):
    return any(s.update_in_flight for s in _states(snapshot))


def _evaluation_cursors(snapshot):
    return [[s.iteration, s.evaluation_attempts, s.termination_code] for s in _states(snapshot)]


def _valid_evaluation_cursors(cursors, previous):
    if not isinstance(cursors, list) or not 2 <= len(cursors) <= 1024:
        return False
    if not all(
        isinstance(c, list)
        and len(c) == 3
        and all(type(v) is int for v in c)
        and 0 <= c[0] < 2**53
        and 0 <= c[1] < 2**53
        and c[2] in {-1, 0, 10, 20, 21, 30, 31}
        and not (c[1] and c[2])
        for c in cursors
    ):
        return False
    targets = {i + 1 for i, a, _ in cursors if a}
    if len(targets) != 1:
        return False
    target = targets.pop()
    if any(i > target or (not a and not code and i != target) for i, a, code in cursors):
        return False
    if previous is None:
        return True
    return (
        len(cursors) == len(previous)
        and {i + 1 for i, a, _ in previous if a} == {target}
        and cursors != previous
        and all(
            a == b
            if b[2] or (b[0] == target and not b[1])
            else ((a[0] == b[0] and (a[1] > b[1] or bool(a[2]))) or (a[0] == b[0] + 1 and not a[1]))
            for a, b in zip(cursors, previous, strict=True)
        )
    )


def _stepsize_needed(snapshot):
    states = _states(snapshot)
    return all(s.supports_stepsize_search and s.adapting for s in states) and (
        any(s.stepsize_search_active for s in states)
        or all(s.trajectory_ready for s in states)
        and any(not s.pending_warmup_draw for s in states)
    )


def _stepsize_cursors(snapshot):
    return [
        [
            s.leapfrogs_completed,
            s.stepsize_probes,
            int(s.stepsize_search_active),
            int(s.pending_warmup_draw),
        ]
        for s in _states(snapshot)
    ]


def _valid_stepsize_cursors(cursors, previous, kind):
    if (
        not isinstance(cursors, list)
        or not 1 <= len(cursors) <= 1024
        or (kind == "sampler" and len(cursors) != 1)
    ):
        return False
    if (
        not all(
            isinstance(c, list)
            and len(c) == 4
            and all(type(v) is int for v in c)
            and 0 <= c[0] <= 2**31 - 1
            and 0 <= c[1] <= 4096
            and c[2] in (0, 1)
            and c[3] in (0, 1)
            and bool(c[0]) == bool(c[3])
            and (not c[1] if not c[2] else c[1] > 0)
            for c in cursors
        )
        or len({c[3] for c in cursors}) != 1
    ):
        return False
    if previous["phase"] == _STEPSIZE_PHASE:
        prior = previous["stepsize_cursors"]
        return (
            len(prior) == len(cursors)
            and prior != cursors
            and all(
                a[0] == b[0] and a[3] == b[3] and (a == b if not b[2] else not a[2] or a[1] > b[1])
                for a, b in zip(cursors, prior, strict=True)
            )
        )
    if previous["phase"] == "initial":
        return not any(c[0] for c in cursors)
    if previous["phase"] == "warmup_leapfrog":
        return [c[0] for c in cursors] == previous.get(
            "leapfrog_cursors", [previous.get("leapfrog_cursor")]
        )
    return False


def _ready(snapshot):
    return all(s.trajectory_ready for s in _states(snapshot))


def _leapfrog_cursors(snapshot):
    return [s.leapfrogs_completed for s in _states(snapshot)]


def _valid_cursors(cursors, previous):
    return (
        isinstance(cursors, list)
        and 1 <= len(cursors) <= 1024
        and all(type(c) is int and 0 < c <= 2**31 - 1 for c in cursors)
        and (
            previous is None
            or (
                len(cursors) == len(previous)
                and all(a >= b for a, b in zip(cursors, previous, strict=True))
                and cursors != previous
            )
        )
    )


@dataclass(frozen=True)
class RunStatus:
    """Progress of the latest job; budgets are requested, not actual iterations.

    Native algorithms may finish early. ``state`` on the run provides their
    actual iteration counters, termination codes and adaptation progress.
    """

    lifecycle: str
    committed_blocks: int
    phase: str | None
    requested: int
    committed_budget: int


def _hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify(path, expected):
    if _hash_file(path) != expected:
        raise ValueError(f"Checkpoint run checksum mismatch: {path}")


def _write_file(path, payload):
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _shared_path(root, digest):
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(ch not in "0123456789abcdef" for ch in digest)
    ):
        raise ValueError("Invalid shared checkpoint manifest digest")
    return root / "manifests" / (digest + ".json")


def _write_shared(root, value):
    # Content addresses are based on the exact lossless encoding, not equality
    # of Python floats (which would conflate -0.0 and +0.0).
    payload = _checkpoint.canonical_json(_encode(value))
    digest = _checkpoint.digest(payload)
    path = _shared_path(root, digest)
    if path.exists():
        _verify(path, digest)
    else:
        path.parent.mkdir(exist_ok=True)
        # Only one writer owns the journal. Publish the immutable blob before
        # publishing any generation referencing it. A crash can leave an
        # unreferenced blob, but cannot leave a commit pointing into staging.
        fd, temporary = tempfile.mkstemp(prefix=".pending-manifest-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return digest


def _valid_shared(root, shared):
    if not isinstance(shared, dict) or set(shared) != {"base", "tuning"}:
        return False
    return _shared_path(root, shared["base"]).is_file() and (
        shared["tuning"] is None or _shared_path(root, shared["tuning"]).is_file()
    )


def _read_shared(root, name, digest, cache):
    if digest is None and name == "tuning":
        return None
    if cache is not None and name in cache and cache[name][0] == digest:
        return cache[name][1]
    path = _shared_path(root, digest)
    payload = path.read_bytes()
    if _checkpoint.digest(payload) != digest:
        raise ValueError(f"Checkpoint run checksum mismatch: {path}")
    value = _decode(json.loads(payload))
    if cache is not None:
        # At most the most recent base and tuning are retained, and only for
        # the duration of a private read operation that exposes no shared fit.
        cache[name] = (digest, value)
    return value


def _write_fit(path, fit, shared_root=None):
    manifest, raw = _result_manifest(fit)
    shared = None
    if shared_root is not None:
        if set(manifest) != _BASE_FIELDS | _DYNAMIC_FIELDS | {"tuning"}:
            raise ValueError("Unsupported compact sampling manifest fields")
        tuning = manifest.pop("tuning")
        base = {name: manifest.pop(name) for name in sorted(_BASE_FIELDS)}
        shared = {
            "base": _write_shared(shared_root, base),
            "tuning": None if tuning is None else _write_shared(shared_root, tuning),
        }
    payload = _checkpoint.canonical_json(_encode(manifest))
    with path.open("xb") as stream:
        np.savez(stream, raw=raw, manifest=np.frombuffer(payload, dtype=np.uint8))
        stream.flush()
        os.fsync(stream.fileno())
    return shared


def _read_fit(path, record, *, shared_cache=None, packed=None):
    if packed is None:
        _verify(path, record["output_sha256"])
        source = nullcontext(path)
    else:
        source = _draw_segments._open_packed(packed, record["output_sha256"])
    with source as stream, np.load(stream, allow_pickle=False) as archive:
        if set(archive.files) != {"raw", "manifest"}:
            raise ValueError("Invalid checkpoint run output archive")
        encoded = archive["manifest"]
        if encoded.dtype != np.uint8 or encoded.ndim != 1:
            raise ValueError("Invalid checkpoint run result manifest")
        manifest = _decode(json.loads(encoded.tobytes()))
        raw = archive["raw"]
    if "output_shared" in record:
        shared = record["output_shared"]
        if not _valid_shared(path.parent.parent, shared):
            raise ValueError("Invalid or missing shared checkpoint manifest")
        base = _read_shared(path.parent.parent, "base", shared["base"], shared_cache)
        tuning = _read_shared(path.parent.parent, "tuning", shared["tuning"], shared_cache)
        if (
            not isinstance(base, dict)
            or set(base) != _BASE_FIELDS
            or (not isinstance(manifest, dict) or set(manifest) != _DYNAMIC_FIELDS)
            or (tuning is not None and not isinstance(tuning, dict))
        ):
            raise ValueError("Invalid compact sampling manifest fields")
        manifest = {**base, **manifest, "tuning": tuning}
    if (
        manifest["version"] != _SCHEMA
        or manifest["type"] != "StanMCMC"
        or manifest["warmup"] != 0
        or raw.dtype != np.float64
        or raw.ndim != 3
        or raw.shape[0] != record["rows"]
    ):
        raise ValueError("Invalid checkpoint run sampling block")
    settings = manifest["fields"]["_inference_settings"]
    if (
        settings["stateful_phase"] != record["phase"]
        or settings["transition_start"] != record["start"]
        or settings["transition_stop"] != record["start"] + record["rows"]
    ):
        raise ValueError("Checkpoint run sampling block offsets do not match")
    return manifest, raw


def _write_traces(path, traces):
    payload = [
        {"task_id": t.task_id, "resolution": t.resolution, "columns": t.columns, "values": t.values}
        for t in traces
    ]
    _write_file(path, _checkpoint.canonical_json(_encode(payload)))


def _read_traces(path, record):
    _verify(path, record["trace_sha256"])
    rows = _decode(json.loads(path.read_bytes()))
    traces = []
    ids = set()
    if not isinstance(rows, list) or not rows:
        raise ValueError("Invalid checkpoint diagnostic archive")
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"task_id", "resolution", "columns", "values"}:
            raise ValueError("Invalid checkpoint diagnostic fields")
        task, resolution, columns, values = (
            row[k] for k in ("task_id", "resolution", "columns", "values")
        )
        if (
            type(task) is not int
            or task < 1
            or task in ids
            or resolution not in {"block", "step"}
            or not isinstance(columns, tuple)
            or not columns
            or columns[0] != "iteration"
            or not all(isinstance(c, str) for c in columns)
            or len(set(columns)) != len(columns)
            or not isinstance(values, np.ndarray)
            or values.dtype != np.float64
            or values.ndim != 2
            or values.shape[1] != len(columns)
            or not len(values)
            or len(values) > (max(1, record["budget"]) if resolution == "step" else 1)
        ):
            raise ValueError("Invalid checkpoint diagnostic rows")
        ids.add(task)
        values.setflags(write=False)
        traces.append(
            CheckpointTrace(
                record["index"],
                record["phase"],
                _METHOD[record["kind"]],
                task,
                resolution,
                columns,
                values,
            )
        )
    return tuple(traces)


def _write_evaluations(path, traces):
    payload = [
        {"task_id": t.task_id, "seen": t.seen, "limit": t.limit, "values": t.values} for t in traces
    ]
    _write_file(path, _checkpoint.canonical_json(_encode(payload)))


def _read_evaluations(path, record):
    _verify(path, record["evaluation_sha256"])
    payload = _decode(json.loads(path.read_bytes()))
    if not isinstance(payload, list) or not payload:
        raise ValueError("Invalid native evaluation archive")
    result = []
    ids = set()
    for row in payload:
        if not isinstance(row, dict) or set(row) != {"task_id", "seen", "limit", "values"}:
            raise ValueError("Invalid native evaluation archive fields")
        trace = EvaluationTrace(phase=record["phase"], generation=record["index"], **row)
        if trace.task_id in ids:
            raise ValueError("Duplicate native evaluation task")
        ids.add(trace.task_id)
        result.append(trace)
    return tuple(result)


def _folder(root, index):
    return root / f"{index:012d}"


def _records(root, segments=None):
    """Read published generations only, ignoring abandoned staging directories."""
    if segments is None:
        segments = _draw_segments._load_index(root)
    records = []
    seen_posterior = False
    folders = sorted(p for p in root.iterdir() if p.name.isdigit())
    for i, folder in enumerate(folders):
        if folder != _folder(root, i) or not folder.is_dir():
            raise ValueError("Missing or invalid checkpoint run generation")
        record = json.loads((folder / "commit.json").read_bytes())
        if not isinstance(record, dict):
            raise ValueError("Invalid checkpoint run commit")
        checksum = record.pop("sha256", None)
        if checksum != _checkpoint.digest(_checkpoint.canonical_json(record)):
            raise ValueError("Checkpoint run commit checksum mismatch")
        schema = record.get("schema")
        sampling = record.get("kind") in _SAMPLERS
        extra = set()
        if schema == _TRACE_SCHEMA_RUN or (schema == _EVALUATION_SCHEMA_RUN and not sampling):
            extra.add("trace_sha256")
        if schema in _COMPACT_SCHEMAS:
            extra.add("output_shared")
        if schema in {_EVALUATION_SCHEMA_RUN, _COMPACT_EVALUATION_SCHEMA_RUN}:
            extra.add("evaluation_sha256")
        if schema == _MC_SCHEMA_RUN:
            extra.add("mc_cursor")
            if "evaluation_sha256" in record:
                extra.add("evaluation_sha256")
        if schema in {
            _LEAPFROG_SCHEMA_RUN,
            _MULTI_LEAPFROG_SCHEMA_RUN,
            _SEARCH_SCHEMA_RUN,
            _MULTI_SEARCH_SCHEMA_RUN,
            _STEPSIZE_SCHEMA_RUN,
        }:
            extra.add(
                {
                    _LEAPFROG_SCHEMA_RUN: "leapfrog_cursor",
                    _MULTI_LEAPFROG_SCHEMA_RUN: "leapfrog_cursors",
                    _SEARCH_SCHEMA_RUN: "evaluation_cursor",
                    _MULTI_SEARCH_SCHEMA_RUN: "evaluation_cursors",
                    _STEPSIZE_SCHEMA_RUN: "stepsize_cursors",
                }[schema]
            )
            if "evaluation_sha256" in record:
                extra.add("evaluation_sha256")
        if (
            set(record)
            != {
                "schema",
                "index",
                "kind",
                "phase",
                "budget",
                "start",
                "rows",
                "state_sha256",
                "output_sha256",
                "previous",
            }
            | extra
            or schema
            not in {
                _SCHEMA_RUN,
                _TRACE_SCHEMA_RUN,
                _EVALUATION_SCHEMA_RUN,
                _LEAPFROG_SCHEMA_RUN,
                _MC_SCHEMA_RUN,
                _MULTI_LEAPFROG_SCHEMA_RUN,
                _SEARCH_SCHEMA_RUN,
                _MULTI_SEARCH_SCHEMA_RUN,
                _STEPSIZE_SCHEMA_RUN,
                *_COMPACT_SCHEMAS,
            }
            or record["index"] != i
            or record["kind"] not in _KINDS
            or not all(
                type(record[k]) is int and record[k] >= 0 for k in ("budget", "start", "rows")
            )
            or record["previous"] != (records[-1]["sha256"] if records else None)
        ):
            raise ValueError("Invalid checkpoint run commit")
        sampling = record["kind"] in _SAMPLERS
        if i == 0:
            valid = (
                schema
                not in {
                    _LEAPFROG_SCHEMA_RUN,
                    _MC_SCHEMA_RUN,
                    _MULTI_LEAPFROG_SCHEMA_RUN,
                    _SEARCH_SCHEMA_RUN,
                    _MULTI_SEARCH_SCHEMA_RUN,
                    _STEPSIZE_SCHEMA_RUN,
                }
                and record["phase"] == "initial"
                and not any(record[k] for k in ("budget", "start", "rows"))
            )
        elif schema == _STEPSIZE_SCHEMA_RUN:
            previous = records[-1]
            valid = (
                sampling
                and record["kind"] == records[0]["kind"]
                and record["phase"] == _STEPSIZE_PHASE
                and not seen_posterior
                and record["budget"] == record["rows"] == 0
                and record["start"] == previous["start"] + previous["rows"]
                and _valid_stepsize_cursors(record["stepsize_cursors"], previous, record["kind"])
            )
        elif schema in {_LEAPFROG_SCHEMA_RUN, _MULTI_LEAPFROG_SCHEMA_RUN}:
            previous = records[-1]
            multi = schema == _MULTI_LEAPFROG_SCHEMA_RUN
            valid = (
                record["kind"]
                == records[0]["kind"]
                == ("sampler_collection" if multi else "sampler")
                and record["phase"] in _LEAPFROG_PHASES
                and record["budget"] == record["rows"] == 0
                and record["start"] == previous["start"] + previous["rows"]
                and not (seen_posterior and record["phase"] == "warmup_leapfrog")
                and (
                    previous["phase"] != _STEPSIZE_PHASE
                    or (
                        record["phase"] == "warmup_leapfrog"
                        and not any(c[3] for c in previous["stepsize_cursors"])
                    )
                )
                and (
                    previous["phase"] not in _LEAPFROG_PHASES
                    or previous["phase"] == record["phase"]
                )
                and (
                    _valid_cursors(record["leapfrog_cursors"], previous.get("leapfrog_cursors"))
                    if multi
                    else _valid_cursors(
                        [record["leapfrog_cursor"]],
                        [previous["leapfrog_cursor"]] if "leapfrog_cursor" in previous else None,
                    )
                )
            )
        elif schema == _MULTI_SEARCH_SCHEMA_RUN:
            previous = records[-1]
            valid = (
                record["kind"] == records[0]["kind"] == "pathfinder_collection"
                and record["phase"] == _SEARCH_PHASE
                and record["budget"] == record["rows"] == record["start"] == 0
                and _valid_evaluation_cursors(
                    record["evaluation_cursors"], previous.get("evaluation_cursors")
                )
            )
        elif schema == _SEARCH_SCHEMA_RUN:
            previous = records[-1]
            valid = (
                record["kind"] == records[0]["kind"]
                and record["kind"] in _SEARCH_KINDS - {"pathfinder_collection"}
                and record["phase"] == _SEARCH_PHASE
                and record["budget"] == record["rows"] == record["start"] == 0
                and type(record["evaluation_cursor"]) is int
                and previous.get("evaluation_cursor", 0) < record["evaluation_cursor"] < 2**53
            )
        elif schema == _MC_SCHEMA_RUN:
            previous = records[-1]
            valid = (
                record["kind"] == records[0]["kind"] == "variational"
                and record["phase"] in _MC_PHASES
                and record["budget"] == record["rows"] == record["start"] == 0
                and type(record["mc_cursor"]) is int
                and 0 < record["mc_cursor"] < 2**53
                and record["mc_cursor"] > previous.get("mc_cursor", 0)
                and (previous["phase"] not in _MC_PHASES or previous["phase"] == record["phase"])
                and not (record["phase"] == "mc_adapt" and previous["phase"] == "advance")
            )
        else:
            phases = {"warmup", "posterior"} if sampling else {"advance", "adapt"}
            valid = (
                record["kind"] == records[0]["kind"]
                and record["phase"] in phases
                and record["budget"] > 0
                and record["rows"] == (record["budget"] if sampling else 0)
                and record["start"] == records[-1]["start"] + records[-1]["rows"]
                and not (record["phase"] == "warmup" and seen_posterior)
                and (
                    records[-1]["phase"] not in _LEAPFROG_PHASES
                    or record["phase"]
                    == ("warmup" if records[-1]["phase"] == "warmup_leapfrog" else "posterior")
                )
                and (records[-1]["phase"] != _SEARCH_PHASE or record["phase"] == "advance")
                and (records[-1]["phase"] != _STEPSIZE_PHASE or record["phase"] == "warmup")
                and not (record["phase"] == "adapt" and record["kind"] != "variational")
                and not (record["phase"] == "adapt" and records[-1]["phase"] == "advance")
                and (
                    records[-1]["phase"] not in _MC_PHASES
                    or records[-1]["phase"] == "mc_" + record["phase"]
                )
            )
        compact = schema in _COMPACT_SCHEMAS
        if compact:
            valid = (
                valid
                and sampling
                and (
                    (i == 0 and schema == _COMPACT_SCHEMA_RUN and record["output_shared"] is None)
                    or (
                        i > 0
                        and records[0]["schema"] == _COMPACT_SCHEMA_RUN
                        and record["rows"] > 0
                        and _valid_shared(root, record["output_shared"])
                    )
                )
            )
        elif i > 0 and record["rows"] and records[0]["schema"] == _COMPACT_SCHEMA_RUN:
            valid = False
        packed = segments.get(i)
        if (
            not valid
            or bool(record["output_sha256"]) != bool(record["rows"])
            or bool(record["rows"]) != (packed is not None or (folder / "draws.npz").is_file())
            or (packed is not None and packed.digest != record["output_sha256"])
            or ("trace_sha256" in extra) != bool(record.get("trace_sha256"))
            or bool(record.get("trace_sha256")) != (folder / "diagnostics.json").is_file()
            or ("evaluation_sha256" in extra) != bool(record.get("evaluation_sha256"))
            or bool(record.get("evaluation_sha256")) != (folder / "evaluations.json").is_file()
            or (schema == _EVALUATION_SCHEMA_RUN and i == 0)
            or (sampling and schema == _TRACE_SCHEMA_RUN)
        ):
            raise ValueError("Invalid checkpoint run generation contents")
        record["sha256"] = checksum
        retired = _is_retired(folder, record)
        if not retired and not (folder / "state.zip").is_file():
            raise ValueError("Missing checkpoint run native state")
        records.append(record)
        seen_posterior |= record["phase"] in {"posterior", "leapfrog"}
    if not records:
        raise ValueError("No committed checkpoint run found")
    if any(index >= len(records) for index in segments):
        raise ValueError("Draw segment references an uncommitted generation")
    if _is_retired(_folder(root, records[-1]["index"]), records[-1]):
        raise ValueError("Latest checkpoint run state must not be retired")
    return records


class CheckpointRun:
    """Own an explicit algorithm and publish each completed or in-flight block.

    Use a context manager. At most one writer may own a run directory. Pause
    stops at a committed block boundary; it never interrupts a native call.
    Only complete generations are visible after a process interruption. This
    is a local filesystem journal, not a distributed or power-loss-safe DB.
    """

    def __init__(
        self,
        model,
        directory,
        data=None,
        *,
        method="sample",
        retention=None,
        on_progress=None,
        compact_draws=False,
        **options,
    ):
        if method not in _METHODS:
            raise ValueError(f"Unsupported checkpoint run method: {method}")
        if type(compact_draws) is not bool:
            raise TypeError("compact_draws must be a bool")
        if compact_draws and _METHODS[method] not in {"sampler", "samplers"}:
            raise ValueError("Compact draws are supported only for sampling runs")
        policy = _policy(retention)
        self._compact_draws = compact_draws
        self._setup(model, directory, create=True, on_progress=on_progress)
        try:
            self._retention = policy
            if retention is not None:
                _save_policy(self.directory, policy)
            self._session = getattr(model, _METHODS[method])(data, **options)
            self._kind = self._session.metadata["kind"]
            self._snapshot = self._session.state
            self._commit("initial", 0, None)
        except BaseException:
            self.close()
            raise

    def _setup(self, model, directory, *, create, on_progress=None):
        if on_progress is not None and not callable(on_progress):
            raise TypeError("on_progress must be callable or None")
        self._on_progress = on_progress
        self.directory = Path(directory).expanduser().absolute()
        if create:
            self.directory.mkdir(parents=True, exist_ok=False)
        elif not self.directory.is_dir():
            raise NotADirectoryError(self.directory)
        self._writer = FileLock(self.directory / ".writer.lock", thread_local=False)
        self._writer.acquire(timeout=0)
        self._model = model
        self._lock = RLock()
        self._stop = Event()
        self._native_stop = None
        self._thread = None
        self._future = None
        self._session = None
        self._closed = False
        self._closing = False
        self._failed = False
        self._records = []
        self._segment_index = {}
        self._segment_signature = None
        self._verification_cache = {}
        self._phase = None
        self._requested = self._budget = 0

    @classmethod
    def restore(cls, model, directory, *, on_progress=None):
        """Restore the most recent committed generation of a trusted run."""
        run = cls.__new__(cls)
        run._setup(model, directory, create=False, on_progress=on_progress)
        try:
            run._records = _records(run.directory, run._segments(force=True))
            run._compact_draws = run._records[0]["schema"] == _COMPACT_SCHEMA_RUN
            run._retention = _load_policy(run.directory)
            run._kind = run._records[0]["kind"]
            run._restore_latest()
            run._compact_states(run._retention)
            _draw_segments._cleanup(run.directory, run._segment_index)
            return run
        except BaseException:
            run.close()
            raise

    def _restore_latest(self):
        record = self._records[-1]
        path = _folder(self.directory, record["index"]) / "state.zip"
        _verify(path, record["state_sha256"])
        session = load_checkpoint(path, model=self._model)
        try:
            if session.metadata["kind"] != self._kind:
                raise ValueError("Checkpoint run algorithm kind mismatch")
            state = session.state
            if self._kind in _SAMPLERS:
                states = state if isinstance(state, tuple) else (state,)
                total = record["start"] + record["rows"]
                warmup = sum(r["rows"] for r in self._records if r["phase"] == "warmup")
                if any(s.iteration != total or s.warmup_completed != warmup for s in states):
                    raise ValueError("Checkpoint run draw count does not match native state")
                if record["phase"] == _STEPSIZE_PHASE:
                    if _stepsize_cursors(state) != record["stepsize_cursors"] or any(
                        not s.adapting or not s.supports_stepsize_search for s in states
                    ):
                        raise ValueError(
                            "Checkpoint run step-size cursor does not match native state"
                        )
                elif record["phase"] in _LEAPFROG_PHASES:
                    expected = record.get("leapfrog_cursors", [record.get("leapfrog_cursor")])
                    if _leapfrog_cursors(state) != expected or any(
                        not s.trajectory_in_flight
                        or s.pending_warmup_draw
                        or s.stepsize_search_active
                        or s.adapting != (record["phase"] == "warmup_leapfrog")
                        for s in states
                    ):
                        raise ValueError(
                            "Checkpoint run leapfrog cursor does not match native state"
                        )
                elif any(
                    s.trajectory_in_flight
                    or (s.stepsize_search_active and record["phase"] != "initial")
                    for s in states
                ):
                    raise ValueError("Unexpected in-flight sampler checkpoint")
            elif self._kind == "variational":
                updates = sum(r["budget"] for r in self._records if r["phase"] == "advance")
                if state.iteration != updates:
                    raise ValueError("Checkpoint run ADVI update count does not match native state")
                if state.adapting and state.adaptation.updates_completed != sum(
                    r["budget"] for r in self._records if r["phase"] == "adapt"
                ):
                    raise ValueError("Checkpoint run eta update count does not match native state")
                if record["phase"] in _MC_PHASES:
                    if (
                        not state.update_in_flight
                        or state.evaluation_attempts != record["mc_cursor"]
                        or state.adapting != (record["phase"] == "mc_adapt")
                    ):
                        raise ValueError(
                            "Checkpoint run Monte Carlo cursor does not match native state"
                        )
                elif state.update_in_flight:
                    raise ValueError("Unexpected in-flight ADVI checkpoint")
            elif self._kind == "pathfinder_collection":
                if record["phase"] == _SEARCH_PHASE:
                    if (
                        not _in_flight(state)
                        or _evaluation_cursors(state) != record["evaluation_cursors"]
                    ):
                        raise ValueError(
                            "Checkpoint run multipath search cursor does not match native state"
                        )
                elif _in_flight(state):
                    raise ValueError("Unexpected in-flight multipath checkpoint")
            elif self._kind in _SEARCH_KINDS:
                if record["phase"] == _SEARCH_PHASE:
                    if (
                        not state.update_in_flight
                        or state.evaluation_attempts != record["evaluation_cursor"]
                        or state.iteration
                        != sum(r["budget"] for r in self._records if r["phase"] == "advance")
                    ):
                        raise ValueError("Checkpoint run search cursor does not match native state")
                elif state.update_in_flight:
                    raise ValueError("Unexpected in-flight search checkpoint")
        except BaseException:
            session.close()
            raise
        if self._session is not None:
            self._session.close()
        self._session = session
        self._snapshot = state

    def _commit(self, phase, budget, fit, observations=None, evaluations=(), *, snapshot=None):
        # One atomic directory publication is the transaction boundary. Never
        # publish output ahead of its corresponding native RNG state (or vice versa).
        index = len(self._records)
        previous = self._records[-1] if index else None
        stage = Path(tempfile.mkdtemp(prefix=".pending-", dir=self.directory))
        try:
            checkpoint = self._session.save(stage / "state.zip")
            output_hash = shared = None
            rows = 0
            if fit is not None:
                rows = fit.num_draws_sampling
                if self._compact_draws:
                    shared = _write_fit(stage / "draws.npz", fit, self.directory)
                else:
                    _write_fit(stage / "draws.npz", fit)
                output_hash = _hash_file(stage / "draws.npz")
            record = {
                "schema": _SCHEMA_RUN,
                "index": index,
                "kind": self._kind,
                "phase": phase,
                "budget": budget,
                "start": previous["start"] + previous["rows"] if previous else 0,
                "rows": rows,
                "state_sha256": _hash_file(checkpoint),
                "output_sha256": output_hash,
                "previous": previous["sha256"] if previous else None,
            }
            # Snapshot before publication, so native inspection failure cannot
            # leave a successfully published generation marked as uncommitted.
            if snapshot is None:
                snapshot = self._session.state
            if self._kind in _SAMPLERS:
                states = snapshot if isinstance(snapshot, tuple) else (snapshot,)
                if rows != budget or any(s.iteration != record["start"] + rows for s in states):
                    raise RuntimeError("Incomplete checkpoint run sampler block")
                if phase == _STEPSIZE_PHASE:
                    cursors = _stepsize_cursors(snapshot)
                    if (
                        rows
                        or budget
                        or any(not s.adapting or not s.supports_stepsize_search for s in states)
                        or not _valid_stepsize_cursors(cursors, previous, self.kind)
                    ):
                        raise RuntimeError("Invalid checkpoint run step-size block")
                    record["schema"] = _STEPSIZE_SCHEMA_RUN
                    record["stepsize_cursors"] = cursors
                elif phase in _LEAPFROG_PHASES:
                    cursors = _leapfrog_cursors(snapshot)
                    prior = previous.get(
                        "leapfrog_cursors",
                        [previous["leapfrog_cursor"]] if "leapfrog_cursor" in previous else None,
                    )
                    if (
                        rows
                        or budget
                        or any(
                            s.adapting != (phase == "warmup_leapfrog")
                            or not s.trajectory_in_flight
                            or s.pending_warmup_draw
                            or s.stepsize_search_active
                            for s in states
                        )
                        or not _valid_cursors(cursors, prior)
                    ):
                        raise RuntimeError("Invalid checkpoint run leapfrog block")
                    if self.kind == "sampler_collection":
                        record["schema"] = _MULTI_LEAPFROG_SCHEMA_RUN
                        record["leapfrog_cursors"] = cursors
                    else:
                        record["schema"] = _LEAPFROG_SCHEMA_RUN
                        record["leapfrog_cursor"] = cursors[0]
                elif any(
                    s.trajectory_in_flight or (s.stepsize_search_active and phase != "initial")
                    for s in states
                ):
                    raise RuntimeError("Incomplete checkpoint run sampler transition")
                traces = ()
            elif phase in _MC_PHASES:
                if (
                    self.kind != "variational"
                    or budget
                    or rows
                    or not snapshot.update_in_flight
                    or snapshot.adapting != (phase == "mc_adapt")
                    or snapshot.evaluation_attempts <= previous.get("mc_cursor", 0)
                    or snapshot.iteration != self._snapshot.iteration
                    or snapshot.adapting
                    and snapshot.adaptation.updates_completed
                    != self._snapshot.adaptation.updates_completed
                ):
                    raise RuntimeError("Invalid checkpoint run Monte Carlo block")
                record["schema"] = _MC_SCHEMA_RUN
                record["mc_cursor"] = snapshot.evaluation_attempts
                traces = ()  # No completed-update observation has occurred.
            elif phase == _SEARCH_PHASE and self.kind == "pathfinder_collection":
                cursors = _evaluation_cursors(snapshot)
                if (
                    budget
                    or rows
                    or not _valid_evaluation_cursors(cursors, previous.get("evaluation_cursors"))
                ):
                    raise RuntimeError("Invalid checkpoint run multipath evaluation block")
                record["schema"] = _MULTI_SEARCH_SCHEMA_RUN
                record["evaluation_cursors"] = cursors
                traces = ()
            elif phase == _SEARCH_PHASE:
                if (
                    self.kind not in _SEARCH_KINDS
                    or budget
                    or rows
                    or not snapshot.update_in_flight
                    or snapshot.evaluation_attempts <= previous.get("evaluation_cursor", 0)
                    or snapshot.iteration != self._snapshot.iteration
                ):
                    raise RuntimeError("Invalid checkpoint run search block")
                record["schema"] = _SEARCH_SCHEMA_RUN
                record["evaluation_cursor"] = snapshot.evaluation_attempts
                traces = ()
            else:
                if self.kind in _SEARCH_KINDS | {"variational"} and _in_flight(snapshot):
                    raise RuntimeError("Incomplete checkpoint run algorithm update")
                resolution = "step" if observations is not None else "block"
                if observations is None:
                    observations = {}
                    _observe(self.kind, snapshot, observations)
                traces = _state_traces(self.kind, record, observations, resolution)
                _write_traces(stage / "diagnostics.json", traces)
                record["schema"] = _TRACE_SCHEMA_RUN
                record["trace_sha256"] = _hash_file(stage / "diagnostics.json")
            if evaluations:
                evaluations = tuple(replace(t, generation=index) for t in evaluations)
                if any(t.phase != phase for t in evaluations):
                    raise RuntimeError("Wrong native evaluation phase")
                if {t.task_id for t in evaluations} != {
                    _task_id(state, i) for i, state in enumerate(_states(snapshot))
                } or len({t.task_id for t in evaluations}) != len(evaluations):
                    raise RuntimeError("Incomplete native evaluation tasks")
                _write_evaluations(stage / "evaluations.json", evaluations)
                if phase not in _PARTIAL_PHASES:
                    record["schema"] = _EVALUATION_SCHEMA_RUN
                record["evaluation_sha256"] = _hash_file(stage / "evaluations.json")
            if self._compact_draws and (index == 0 or rows):
                record["schema"] = (
                    _COMPACT_EVALUATION_SCHEMA_RUN if evaluations else _COMPACT_SCHEMA_RUN
                )
                record["output_shared"] = shared
            record["sha256"] = _checkpoint.digest(_checkpoint.canonical_json(record))
            _write_file(stage / "commit.json", _checkpoint.canonical_json(record))
            with self._lock:
                target = _folder(self.directory, index)
                if target.exists():
                    raise FileExistsError(target)
                stage.rename(target)
                self._records.append(record)
                self._snapshot = snapshot
                self._budget += budget
                # The new generation is already authoritative. A retirement
                # failure stops the job, but recover() must retain this block.
                keep = self._retention.keep_last
                if keep is not None and index >= keep:
                    old = index - keep
                    if not self._retention.keeps(old, index):
                        self._retire_state(self._records[old])
            return record, traces
        finally:
            if stage.exists():
                shutil.rmtree(stage)

    @property
    def kind(self):
        return self._kind

    @property
    def state(self):
        """Detached state at the last committed boundary, safe to inspect while running."""
        with self._lock:
            return deepcopy(self._snapshot)

    @property
    def cursor(self):
        """Constant-size progress at the last committed boundary, not live native state."""
        with self._lock:
            return snapshot_cursor(self._snapshot, self.kind)

    @property
    def status(self):
        with self._lock:
            lifecycle = (
                "closed"
                if self._closed
                else "failed"
                if self._failed
                else "running"
                if self._busy()
                else "paused"
            )
            return RunStatus(
                lifecycle, len(self._records) - 1, self._phase, self._requested, self._budget
            )

    def snapshot(self):
        """Return status and detached state from the same committed boundary."""
        with self._lock:
            return self.status, deepcopy(self._snapshot)

    def _busy(self):
        return self._future is not None and not self._future.done()

    def _require_idle(self, *, allow_failed=False):
        if self._closed or self._closing:
            raise RuntimeError("Checkpoint run is closed")
        if self._busy():
            raise RuntimeError("Checkpoint run already has an active job")
        if self._failed and not allow_failed:
            raise RuntimeError("Checkpoint run failed; recover() or reopen the run")

    def _budget_for(self, n, phase):
        snapshot = self._snapshot
        first = snapshot[0] if isinstance(snapshot, tuple) else snapshot
        if phase == "warmup":
            if self.kind not in _SAMPLERS or not first.warmup_remaining:
                raise ValueError("No sampler warmup remains")
            remaining = first.warmup_remaining
            n = remaining if n is None else _int(n, "n", 1)
            if n > remaining:
                raise ValueError("Warmup exceeds the configured schedule")
        elif phase == "adapt":
            if self.kind != "variational" or not first.adapting:
                raise ValueError("No deferred ADVI eta adaptation remains")
            remaining = first.adaptation.remaining_upper_bound
            n = remaining if n is None else min(remaining, _int(n, "n", 1))
        elif phase == "advance":
            if self.kind in _SAMPLERS and first.warmup_remaining:
                raise ValueError("Complete sampler warmup before advance()")
            if self.kind == "variational" and first.adapting:
                raise ValueError("Complete eta adaptation before advance()")
            n = _int(n, "n", 1)
        else:
            raise ValueError("phase must be advance, warmup or adapt")
        return n

    def _terminal(self, phase):
        snapshot = self._snapshot
        if phase == "adapt":
            return not snapshot.adapting
        if phase == "advance" and self.kind in {"optimizer", "pathfinder", "pathfinder_collection"}:
            states = snapshot if isinstance(snapshot, tuple) else (snapshot,)
            return all(s.termination_code != 0 for s in states)
        return False

    def _step_observations(self, count, phase):
        observations = {}
        snapshot = self._snapshot
        for _ in range(count):
            done = {
                _task_id(state, i)
                for i, state in enumerate(_states(snapshot))
                if getattr(state, "termination_code", 0) != 0
            }
            if phase == "adapt":
                if not snapshot.adapting:
                    break
                snapshot = self._session.adapt(1)
            else:
                if len(done) == len(_states(snapshot)):
                    break
                snapshot = self._session.advance(1)
            _observe(self.kind, snapshot, observations, skip=done)
        return observations

    def _substep_group(self, operation, done, size, limit, interval):
        """Coalesce partial calls until ready, paused or a time target expires.

        Each native call keeps its existing bound. Preserve the first limit
        events and the full emitted-event count for each task over the group.
        Never buffer more than one bounded event prefix per task plus the
        current call. A failed operation leaves the previous commit authoritative.
        """
        if interval is None:
            return operation(size, limit)
        started = monotonic()
        snapshot, traces = operation(size, limit)
        if not traces:
            while (
                not done(snapshot) and not self._stop.is_set() and monotonic() - started < interval
            ):
                snapshot, _ = operation(size, limit)
            return snapshot, ()
        first = traces
        pieces = [[trace.values] for trace in first]
        retained = [len(trace.values) for trace in first]
        seen = [trace.seen for trace in first]
        while not done(snapshot) and not self._stop.is_set() and monotonic() - started < interval:
            snapshot, traces = operation(size, limit)
            if tuple(t.task_id for t in traces) != tuple(t.task_id for t in first):
                raise RuntimeError("Native evaluation tasks changed within checkpoint group")
            for i, trace in enumerate(traces):
                count = min(limit - retained[i], len(trace.values))
                if count:
                    pieces[i].append(trace.values[:count].copy())
                    retained[i] += count
                seen[i] += trace.seen
        return snapshot, tuple(
            replace(trace, values=np.concatenate(parts, axis=0), seen=count)
            for trace, parts, count in zip(first, pieces, seen, strict=True)
        )

    def _group(self, mode, operation, done, size, limit, interval, native_stop):
        if native_stop is not None:
            return batch_group(
                self._session, self._snapshot, mode, size, limit, interval, native_stop
            )
        return self._substep_group(operation, done, size, limit, interval)

    def _leapfrog_block(self, size, limit):
        if limit is None:
            return self._session.advance_leapfrogs(size), ()
        state, trace = self._session.advance_leapfrogs_traced(size, max_events=limit)
        return state, trace if isinstance(trace, tuple) else (trace,)

    def _work(
        self,
        future,
        n,
        size,
        phase,
        callback,
        trace_steps,
        native_trace_limit,
        leapfrog_block_size,
        evaluation_block_size,
        checkpoint_interval=None,
        native_stop=None,
    ):
        try:
            remaining = n
            while remaining and not self._stop.is_set() and not self._terminal(phase):
                count = (
                    1
                    if leapfrog_block_size is not None or evaluation_block_size is not None
                    else min(remaining, size)
                )
                record_phase = (
                    "posterior" if phase == "advance" and self.kind in _SAMPLERS else phase
                )
                fit = None
                observations = None
                evaluations = ()
                snapshot = None
                if evaluation_block_size is not None:
                    snapshot, evaluations = self._group(
                        "evaluation",
                        self._evaluate_block,
                        lambda s: not _in_flight(s),
                        evaluation_block_size,
                        native_trace_limit,
                        checkpoint_interval,
                        native_stop,
                    )
                    if _in_flight(snapshot):
                        count = 0
                        record_phase = (
                            "mc_" + phase if self.kind == "variational" else _SEARCH_PHASE
                        )
                        evaluations = tuple(replace(t, phase=record_phase) for t in evaluations)
                    elif trace_steps:
                        observations = {}
                        _observe(self.kind, snapshot, observations)
                elif (
                    leapfrog_block_size is not None
                    and phase == "warmup"
                    and _stepsize_needed(self._snapshot)
                ):
                    snapshot, evaluations = self._group(
                        "stepsize",
                        self._stepsize_block,
                        lambda s: not any(x.stepsize_search_active for x in _states(s)),
                        leapfrog_block_size,
                        native_trace_limit,
                        checkpoint_interval,
                        native_stop,
                    )
                    count = 0
                    record_phase = _STEPSIZE_PHASE
                elif leapfrog_block_size is not None and not _ready(self._snapshot):
                    snapshot, evaluations = self._group(
                        "leapfrog",
                        self._leapfrog_block,
                        _ready,
                        leapfrog_block_size,
                        native_trace_limit,
                        checkpoint_interval,
                        native_stop,
                    )
                    count = 0  # In-flight generations do not consume the draw budget.
                    record_phase = "warmup_leapfrog" if phase == "warmup" else "leapfrog"
                elif native_trace_limit is not None:
                    if phase == "warmup":
                        result, evaluations = self._session._warmup(
                            count, raw_fit=True, trace_limit=native_trace_limit
                        )
                    elif phase == "adapt":
                        result, evaluations = self._session.adapt_traced(
                            count, max_events=native_trace_limit
                        )
                    else:
                        result, evaluations = self._session.advance_traced(
                            count, max_events=native_trace_limit
                        )
                    if isinstance(evaluations, EvaluationTrace):
                        evaluations = (evaluations,)
                    if self.kind in _SAMPLERS:
                        fit = result
                elif phase == "warmup":
                    fit = self._session._warmup(count, raw_fit=True)
                elif trace_steps and self.kind not in _SAMPLERS:
                    observations = self._step_observations(count, phase)
                elif phase == "adapt":
                    self._session.adapt(count)
                else:
                    result = self._session.advance(count)
                    if self.kind in _SAMPLERS:
                        fit = result
                record, traces = self._commit(
                    record_phase,
                    count,
                    fit,
                    observations=observations,
                    snapshot=snapshot,
                    **({"evaluations": evaluations} if evaluations else {}),
                )
                remaining -= count
                if callback is not None:
                    try:
                        if fit is not None:
                            traces = _sampling_traces(
                                record, fit.chain_ids, fit._layout.diagnostics, fit.draws()
                            )
                        status = self.status
                        if record_phase in _PARTIAL_PHASES:
                            status = replace(status, phase=record_phase)
                        event = _event(self.kind, status, self._snapshot, traces)
                        if evaluations:
                            event = replace(
                                event,
                                evaluations=tuple(
                                    replace(t, generation=record["index"]) for t in evaluations
                                ),
                            )
                        callback(event)
                    except BaseException as exc:
                        # Observers cannot roll back an already committed block.
                        # Stop this job, but leave the journal usable without recovery.
                        self.pause()
                        future.set_exception(exc)
                        return
            with self._lock:
                status = RunStatus("paused", len(self._records) - 1, phase, n, self._budget)
        except BaseException as exc:
            with self._lock:
                self._failed = True
            future.set_exception(exc)
        else:
            future.set_result(status)

    def submit(
        self,
        n=None,
        *,
        block_size=100,
        phase="advance",
        on_progress=None,
        trace_steps=False,
        native_trace_limit=None,
        leapfrog_block_size=None,
        evaluation_block_size=None,
        checkpoint_interval=None,
        native_batch=True,
    ):
        """Start a background job; returns a concurrent.futures.Future[RunStatus].

        Use asyncio.wrap_future in an async application. Future.cancel() cannot
        stop a running job; call pause() to stop at the next committed boundary.
        on_progress receives a CheckpointEvent per committed block on the worker.
        trace_steps records each completed non-sampler step within the block.
        native_trace_limit records up to that many internal events per task and
        block (with an exact emitted-event count even when truncated).
        leapfrog_block_size opts a NUTS or static HMC sampler or collection
        into durable substeps. Every completed draw is then committed separately
        (block_size does not apply); partial generations consume no draw budget.
        With defer_stepsize_search=True, the leapfrog block size also bounds
        initial and metric-window adaptation probes.
        evaluation_block_size opts ADVI, optimizers or Pathfinder into evaluation-attempt checkpoints.
        It applies to both deferred eta adaptation and main ascent, and partial
        generations do not consume the completed-update budget.
        checkpoint_interval optionally coalesces partial calls up to a target
        elapsed number of seconds. Readiness and pause still force a commit;
        completed transitions/updates are never deferred. It is not a hard
        deadline: native calls, state serialization and fsync may take longer.
        native_batch uses the optional native driver for grouped calls, falling
        back to Python for older model binaries. Set False to use the previous
        Python grouping implementation for comparison.
        """
        size = _int(block_size, "block_size", 1)
        callback = self._on_progress if on_progress is None else on_progress
        if callback is not None and not callable(callback):
            raise TypeError("on_progress must be callable or None")
        if type(native_batch) is not bool:
            raise TypeError("native_batch must be a bool")
        if type(trace_steps) is not bool:
            raise TypeError("trace_steps must be a bool")
        if native_trace_limit is not None:
            native_trace_limit = _limit(native_trace_limit)
            if trace_steps:
                raise ValueError("Choose trace_steps or native_trace_limit, not both")
        if checkpoint_interval is not None:
            checkpoint_interval = _real(checkpoint_interval, "checkpoint_interval")
            if checkpoint_interval <= 0 or (
                leapfrog_block_size is None and evaluation_block_size is None
            ):
                raise ValueError("Positive checkpoint_interval requires substep blocks")
        with self._lock:
            self._require_idle()
            n = self._budget_for(n, phase)
            if leapfrog_block_size is not None:
                leapfrog_block_size = _int(leapfrog_block_size, "leapfrog_block_size", 1)
                if phase not in {"advance", "warmup"} or self.kind not in _SAMPLERS:
                    raise ValueError("Leapfrog blocks require an explicit sampler")
                self._session._leapfrog_state()
            if evaluation_block_size is not None:
                evaluation_block_size = _int(evaluation_block_size, "evaluation_block_size", 1)
                if self.kind not in _SEARCH_KINDS | {"variational"} or phase not in {
                    "advance",
                    "adapt",
                }:
                    raise ValueError(
                        "Evaluation blocks require an explicit optimizer, Pathfinder or ADVI session"
                    )
                if not self._terminal(phase):
                    self._session._evaluation_state()
            self._native_stop = None
            if native_batch and checkpoint_interval is not None and supports_batch(self._session):
                from ._native import Cancel

                self._native_stop = Cancel()
            self._stop.clear()
            self._phase, self._requested, self._budget = phase, n, 0
            future = Future()
            future.set_running_or_notify_cancel()
            self._future = future
            self._thread = Thread(
                target=self._work,
                args=(
                    future,
                    n,
                    size,
                    phase,
                    callback,
                    trace_steps,
                    native_trace_limit,
                    leapfrog_block_size,
                    evaluation_block_size,
                    checkpoint_interval,
                    self._native_stop,
                ),
                name="pystan-checkpoint-run",
            )
            try:
                self._thread.start()
            except BaseException as exc:
                self._thread = None
                future.set_exception(exc)
                raise
            return future

    def _wait(self, future):
        try:
            return future.result()
        except KeyboardInterrupt:
            self.pause()
            raise

    def advance(
        self,
        n=1,
        *,
        block_size=100,
        on_progress=None,
        trace_steps=False,
        native_trace_limit=None,
        leapfrog_block_size=None,
        evaluation_block_size=None,
        checkpoint_interval=None,
        native_batch=True,
    ):
        """Synchronously advance up to n main-phase steps in committed blocks."""
        return self._wait(
            self.submit(
                n,
                block_size=block_size,
                phase="advance",
                on_progress=on_progress,
                trace_steps=trace_steps,
                native_trace_limit=native_trace_limit,
                leapfrog_block_size=leapfrog_block_size,
                evaluation_block_size=evaluation_block_size,
                checkpoint_interval=checkpoint_interval,
                native_batch=native_batch,
            )
        )

    def _evaluate_block(self, n, limit):
        if limit is None:
            return self._session.advance_evaluations(n), ()
        snapshot, trace = self._session.advance_evaluations_traced(n, max_events=limit)
        return snapshot, trace if isinstance(trace, tuple) else (trace,)

    def advance_evaluations(self, n=1, *, native_trace_limit=None):
        """Commit at most n evaluation attempts, stopping at one completed update.

        A partial generation consumes no update budget. A completed update
        publishes its regular diagnostics. No background job callback is sent.
        """
        n = _int(n, "n", 1)
        if native_trace_limit is not None:
            native_trace_limit = _limit(native_trace_limit)
        with self._lock:
            self._require_idle()
            if self.kind not in _SEARCH_KINDS | {"variational"}:
                raise ValueError(
                    "Evaluation blocks require an explicit optimizer, Pathfinder or ADVI session"
                )
            before = self._session._evaluation_state()
            phase = "adapt" if self.kind == "variational" and before.adapting else "advance"
            try:
                after, evaluations = self._evaluate_block(n, native_trace_limit)
                count = int(not _in_flight(after))
                record_phase = (
                    phase
                    if count
                    else ("mc_" + phase if self.kind == "variational" else _SEARCH_PHASE)
                )
                evaluations = tuple(replace(t, phase=record_phase) for t in evaluations)
                self._phase, self._requested, self._budget = phase, 1, 0
                self._commit(record_phase, count, None, evaluations=evaluations, snapshot=after)
            except BaseException:
                self._failed = True
                raise
            return self.state

    def _stepsize_block(self, n, limit):
        if limit is None:
            return self._session.advance_stepsize_evaluations(n), ()
        state, trace = self._session.advance_stepsize_evaluations_traced(n, max_events=limit)
        return state, trace if isinstance(trace, tuple) else (trace,)

    def advance_stepsize_evaluations(self, n=1, *, native_trace_limit=None):
        """Publish a deferred initial or metric-window step-size probe block."""
        n = _int(n, "n", 1)
        if native_trace_limit is not None:
            native_trace_limit = _limit(native_trace_limit)
        with self._lock:
            self._require_idle()
            if self.kind not in _SAMPLERS or not _stepsize_needed(self._snapshot):
                raise ValueError("No deferred step-size search or ready warmup trajectory")
            try:
                after, evaluations = self._stepsize_block(n, native_trace_limit)
                self._phase, self._requested, self._budget = "warmup", 0, 0
                self._commit(_STEPSIZE_PHASE, 0, None, evaluations=evaluations, snapshot=after)
            except BaseException:
                self._failed = True
                raise
            return self.state

    def advance_leapfrogs(self, n=1, *, native_trace_limit=None):
        """Commit partial HMC/NUTS trajectories, without committing any draws.

        Use warmup(1) or advance(1) to finish the trajectory and publish the next draw, or
        use advance(..., leapfrog_block_size=k) to automate partial commits.
        This synchronous manual operation does not dispatch job callbacks.
        """
        n = _int(n, "n", 1)
        if native_trace_limit is not None:
            native_trace_limit = _limit(native_trace_limit)
        with self._lock:
            self._require_idle()
            if self.kind not in _SAMPLERS:
                raise ValueError("Leapfrog blocks require an explicit sampler")
            before = self._session._leapfrog_state()
            if any(s.pending_warmup_draw and s.stepsize_search_active for s in _states(before)):
                raise ValueError("Continue the pending step-size search first")
            if _ready(before):
                return self.state
            try:
                evaluations = ()
                if native_trace_limit is None:
                    after = self._session.advance_leapfrogs(n)
                else:
                    after, trace = self._session.advance_leapfrogs_traced(
                        n, max_events=native_trace_limit
                    )
                    evaluations = trace if isinstance(trace, tuple) else (trace,)
                phase = "warmup_leapfrog" if _states(before)[0].adapting else "leapfrog"
                self._phase, self._requested, self._budget = phase, 0, 0
                self._commit(phase, 0, None, evaluations=evaluations, snapshot=after)
            except BaseException:
                self._failed = True
                raise
            return self.state

    def warmup(
        self,
        n=None,
        *,
        block_size=100,
        on_progress=None,
        trace_steps=False,
        native_trace_limit=None,
        leapfrog_block_size=None,
        checkpoint_interval=None,
        native_batch=True,
    ):
        """Synchronously commit up to n adaptive sampler transitions per chain."""
        return self._wait(
            self.submit(
                n,
                block_size=block_size,
                phase="warmup",
                on_progress=on_progress,
                trace_steps=trace_steps,
                native_trace_limit=native_trace_limit,
                leapfrog_block_size=leapfrog_block_size,
                checkpoint_interval=checkpoint_interval,
                native_batch=native_batch,
            )
        )

    def adapt(
        self,
        n=None,
        *,
        block_size=100,
        on_progress=None,
        trace_steps=False,
        native_trace_limit=None,
        evaluation_block_size=None,
        checkpoint_interval=None,
        native_batch=True,
    ):
        """Synchronously commit deferred ADVI eta-search updates."""
        return self._wait(
            self.submit(
                n,
                block_size=block_size,
                phase="adapt",
                on_progress=on_progress,
                trace_steps=trace_steps,
                native_trace_limit=native_trace_limit,
                evaluation_block_size=evaluation_block_size,
                checkpoint_interval=checkpoint_interval,
                native_batch=native_batch,
            )
        )

    def pause(self):
        """Request a stop between committed blocks; does not wait or discard output."""
        self._stop.set()
        stop = getattr(self, "_native_stop", None)
        if stop is not None:
            stop.request()

    def recover(self):
        """Discard an uncommitted failed block, restoring the last durable state."""
        with self._lock:
            self._require_idle(allow_failed=True)
            if self._failed:
                self._records = _records(self.directory, self._segments(force=True))
                self._restore_latest()
                self._compact_states(self._retention)
                _draw_segments._cleanup(self.directory, self._segment_index)
                self._failed = False
            return self.state

    @property
    def compact_draws(self):
        """Whether completed sampling blocks use content-addressed shared metadata."""
        return self._compact_draws

    @property
    def retention(self):
        """The persisted automatic native-state retention policy."""
        with self._lock:
            return self._retention

    def _retire_state(self, record):
        if record["index"] == self._records[-1]["index"]:
            raise RuntimeError("Cannot retire the latest checkpoint")
        folder = _folder(self.directory, record["index"])
        path = folder / "state.zip"
        if not _is_retired(folder, record):
            # Never excuse a missing or corrupted state as intentional pruning.
            _verify(path, record["state_sha256"])
            _mark_retired(folder, record)
        # If interrupted after publishing the marker, this is safe to retry.
        path.unlink(missing_ok=True)

    def _compact_states(self, policy):
        latest = self._records[-1]["index"]
        for record in self._records[:-1]:
            folder = _folder(self.directory, record["index"])
            if _is_retired(folder, record) or not policy.keeps(record["index"], latest):
                self._retire_state(record)

    def compact(self, retention=None):
        """Retire old native states once, preserving all draws and commit records.

        Use the current automatic policy by default. Requires an idle, open
        writer. Returns storage statistics after compaction. Irreversible.
        """
        with self._lock:
            self._require_idle()
            policy = self._retention if retention is None else _policy(retention)
            _verify(self.checkpoint_path, self._records[-1]["state_sha256"])
            self._compact_states(policy)
            return self.storage()

    def set_retention(self, retention=None):
        """Persist a policy and compact immediately; None disables future pruning.

        A later policy cannot resurrect previously retired native states.
        The policy is published before retirement, so reopening retries any
        interrupted cleanup. Sampling output is never removed.
        """
        policy = _policy(retention)
        with self._lock:
            self._require_idle()
            _verify(self.checkpoint_path, self._records[-1]["state_sha256"])
            _save_policy(self.directory, policy)
            self._retention = policy
            self._compact_states(policy)
            return self.storage()

    @property
    def retained_checkpoints(self):
        """Generation numbers whose native state has not been retired."""
        with self._lock:
            return tuple(
                r["index"]
                for r in self._records
                if not _is_retired(_folder(self.directory, r["index"]), r)
            )

    def _segments(self, *, force=False):
        # Index updates only add immutable locations. Refresh on changes, also
        # allowing a detached, closed reader to see later consolidation.
        with self._lock:
            signature = _draw_segments._index_signature(self.directory)
            if force or signature != self._segment_signature:
                self._segment_index = _draw_segments._load_index(self.directory)
                self._segment_signature = signature
            return self._segment_index

    def _read_draw_fit(self, record, *, shared_cache=None):
        path = _folder(self.directory, record["index"]) / "draws.npz"
        packed = self._segments().get(record["index"])
        kwargs = {"shared_cache": shared_cache} if "output_shared" in record else {}
        if packed is None:
            try:
                return _read_fit(path, record, **kwargs)
            except FileNotFoundError:
                # A different writer may have published a segment between
                # reading the index and opening the loose archive.
                if path.exists():
                    raise
                packed = self._segments(force=True).get(record["index"])
                if packed is None:
                    raise
        return _read_fit(path, record, packed=packed, **kwargs)

    def consolidate_draws(self, *, max_blocks=128, max_bytes=64 * 1024**2):
        """Pack loose sampling archives without changing any generation or draw.

        Each segment contains at least two blocks and at most max_blocks and
        max_bytes. Oversized blocks and singleton groups remain loose. Requires
        an idle, open sampling writer. Returns updated storage statistics.
        """
        max_blocks = _int(max_blocks, "max_blocks", 2)
        max_bytes = _int(max_bytes, "max_bytes", 1, 2**63 - 1)
        with self._lock:
            self._require_idle()
            if self.kind not in _SAMPLERS:
                raise ValueError("Draw consolidation is available only for sampler runs")
            index = self._segments(force=True)
            records = _records(self.directory, index)
            if records != self._records:
                raise ValueError("Checkpoint run history changed unexpectedly")
            try:
                _draw_segments._consolidate(self.directory, records, index, max_blocks, max_bytes)
            finally:
                # Publication can have succeeded even if deleting a redundant
                # loose archive failed. Always reload the authoritative index.
                self._segments(force=True)
            return self.storage()

    def storage(self):
        """Report logical bytes, including redundant, not-yet-unlinked copies."""
        with self._lock:
            retained = state_bytes = draw_bytes = metadata_bytes = diagnostic_bytes = 0
            draw_files = packed_blocks = 0
            segment_paths = set()
            segments = self._segments()
            index_file = self.directory / _draw_segments._INDEX
            if index_file.exists():
                metadata_bytes += index_file.stat().st_size
            policy = self.directory / "retention.json"
            if policy.exists():
                metadata_bytes += policy.stat().st_size
            for record in self._records:
                folder = _folder(self.directory, record["index"])
                path = folder / "state.zip"
                if _is_retired(folder, record):
                    metadata_bytes += (folder / "retired.json").stat().st_size
                else:
                    retained += 1
                    if not path.is_file():
                        raise ValueError("Missing checkpoint run native state")
                if path.exists():
                    state_bytes += path.stat().st_size
                if record["rows"]:
                    packed = segments.get(record["index"])
                    loose = folder / "draws.npz"
                    if packed is not None:
                        if packed.digest != record["output_sha256"]:
                            raise ValueError("Draw segment does not match checkpoint run commit")
                        segment_paths.add(packed.path)
                        packed_blocks += 1
                    if packed is None or loose.exists():
                        draw_bytes += loose.stat().st_size
                        draw_files += 1
                if record.get("trace_sha256"):
                    diagnostic_bytes += (folder / "diagnostics.json").stat().st_size
                if record.get("evaluation_sha256"):
                    diagnostic_bytes += (folder / "evaluations.json").stat().st_size
                metadata_bytes += (folder / "commit.json").stat().st_size
            shared_bytes = sum(
                p.stat().st_size for p in (self.directory / "manifests").glob("*.json")
            )
            draw_bytes += sum(path.stat().st_size for path in segment_paths)
            count = len(self._records)
            return CheckpointStorage(
                count,
                retained,
                count - retained,
                state_bytes,
                draw_bytes,
                metadata_bytes,
                diagnostic_bytes,
                shared_bytes,
                draw_files + len(segment_paths),
                len(segment_paths),
                packed_blocks,
            )

    @property
    def checkpoint_path(self):
        """Latest committed native checkpoint; export it for a stable copy.

        A path returned here can be retired after a subsequent commit.
        """
        with self._lock:
            return _folder(self.directory, self._records[-1]["index"]) / "state.zip"

    def export_checkpoint(self, destination):
        """Copy the latest committed native state, never overwriting a file.

        The exported checkpoint does not contain historical draws. The original
        journal remains authoritative even if exporting is interrupted.
        """
        destination = Path(destination).expanduser().absolute()
        # Hold the lock through the copy: automatic retention could otherwise
        # remove the selected checkpoint while the native worker commits.
        with self._lock:
            record = self._records[-1]
            source = _folder(self.directory, record["index"]) / "state.zip"
            _verify(source, record["state_sha256"])
            output = destination.open("xb")
            try:
                with output, source.open("rb") as stream:
                    shutil.copyfileobj(stream, output)
                    output.flush()
                    os.fsync(output.fileno())
                _verify(destination, record["state_sha256"])
            except BaseException:
                destination.unlink(missing_ok=True)
                raise
        return destination

    def state_at(self, index):
        """Reconstruct a retained native snapshot at a specific generation."""
        index = _int(index, "index", 0)
        with self._lock:
            record = self._records[index]
            folder = _folder(self.directory, index)
            if _is_retired(folder, record):
                raise ValueError(f"Checkpoint generation {index} has been retired")
            path = folder / "state.zip"
            _verify(path, record["state_sha256"])
            with load_checkpoint(path, model=self._model) as session:
                return session.state

    def iter_states(self, *, include_initial=False):
        """Restore detached retained snapshots, skipping explicitly retired states.

        Each snapshot reconstructs its native algorithm context. Use
        retained_checkpoints to see available generation numbers. After close,
        do not read historical states while another writer compacts the journal.
        """
        with self._lock:
            records = tuple(self._records if include_initial else self._records[1:])
        for record in records:
            with self._lock:
                folder = _folder(self.directory, record["index"])
                if _is_retired(folder, record):
                    continue
                state = self.state_at(record["index"])
            yield state

    def verify(self, *, incremental=False):
        """Check commits, retirement markers, retained states, draws and diagnostics.

        The default always reads and hashes every authoritative payload. An
        incremental pass may reuse successful checks of unchanged file stat
        signatures and expected hashes on this run object. Commit chains and
        segment indices are always revalidated. Use full verification after
        copying files or when investigating corruption. Returns the generation
        count, including retired states whose deleted bytes cannot be checked.
        """
        if type(incremental) is not bool:
            raise TypeError("incremental must be a bool")
        with self._lock:
            verification = Verification(self._verification_cache if incremental else {})
            # Do not keep successful checks from an unsuccessful pass.
            self._verification_cache = {}
            segments = self._segments(force=True)
            records = _records(self.directory, segments)
            _load_policy(self.directory)
            shared_verified = set()
            for record in records:
                folder = _folder(self.directory, record["index"])
                path = folder / "state.zip"
                if not _is_retired(folder, record) or path.exists():
                    verification.check(
                        path, record["state_sha256"], _verify, record["state_sha256"]
                    )
                if record["rows"]:
                    if record["index"] not in segments:
                        path = folder / "draws.npz"
                        verification.check(
                            path,
                            record["output_sha256"],
                            _verify,
                            record["output_sha256"],
                        )
                    for digest in (record.get("output_shared") or {}).values():
                        if digest is not None and digest not in shared_verified:
                            path = _shared_path(self.directory, digest)
                            verification.check(path, digest, _verify, digest)
                            shared_verified.add(digest)
                if record.get("trace_sha256"):
                    path = folder / "diagnostics.json"
                    verification.check(path, record["sha256"], _read_traces, record)
                if record.get("evaluation_sha256"):
                    path = folder / "evaluations.json"
                    verification.check(path, record["sha256"], _read_evaluations, record)
            for path, blocks in _draw_segments._by_segment(segments).items():
                expectation = tuple(blocks)
                verification.check(path, expectation, _draw_segments._verify_segment, blocks)
            self._verification_cache = verification.checked
            return len(records)

    def evaluations_at(self, generation):
        """Return internal native event batches for a committed generation."""
        generation = _int(generation, "generation", 0)
        with self._lock:
            record = self._records[generation]
            if not record.get("evaluation_sha256"):
                return ()
            return _read_evaluations(
                _folder(self.directory, generation) / "evaluations.json", record
            )

    def iter_evaluations(self, *, phase=None):
        """Stream internal events from committed blocks, including retired states."""
        with self._lock:
            records = tuple(self._records[1:])
        for record in records:
            if phase is None or record["phase"] == phase:
                yield from self.evaluations_at(record["index"])

    def diagnostics_at(self, generation):
        """Return detached diagnostic batches for one committed generation.

        Legacy non-sampling records can be reconstructed only while their native
        state is retained and the run is open. Retired legacy states yield no rows.
        """
        generation = _int(generation, "generation", 0)
        with self._lock:
            record = self._records[generation]
            folder = _folder(self.directory, generation)
            if record.get("trace_sha256"):
                return _read_traces(folder / "diagnostics.json", record)
            if record["phase"] in _PARTIAL_PHASES:
                return ()
            if self.kind not in _SAMPLERS:
                if self._closed or _is_retired(folder, record):
                    return ()
                observations = {}
                _observe(self.kind, self.state_at(generation), observations)
                return _state_traces(self.kind, record, observations, "block")
        if not record["rows"]:
            return ()
        manifest, raw = self._read_draw_fit(record)
        return _sampling_traces(
            record, manifest["chain_ids"], manifest["layout"]["diagnostics"], raw
        )

    def iter_diagnostics(self, *, phase=None, include_initial=False):
        """Stream one task batch at a time from a snapshot of committed generations."""
        with self._lock:
            records = tuple(self._records if include_initial else self._records[1:])
        for record in records:
            if phase is None or record["phase"] == phase:
                yield from self.diagnostics_at(record["index"])

    def diagnostic_tail(self, column, max_points=250, *, phase=None):
        """Read bounded recent scalar observations per task, newest blocks first.

        ADVI ELBO points use the last actual ELBO evaluation iteration, not the
        ascent iteration; repeated observations of that evaluation are collapsed.
        Adaptation uses eta-search updates as its coordinate.
        """
        limit = _int(max_points, "max_points", 1)
        column = "lp" if column == "lp__" and self.kind not in _SAMPLERS else column
        if phase is None:
            phase = "posterior" if self.kind in _SAMPLERS else "advance"
        with self._lock:
            records = tuple(r for r in self._records if r["phase"] == phase)
            tasks = {_task_id(state, i) for i, state in enumerate(_states(self._snapshot))}
        tails = {task: [] for task in tasks}
        for record in reversed(records):
            for trace in self.diagnostics_at(record["index"]):
                if column not in trace.columns:
                    raise KeyError(column)
                points = tails[trace.task_id]
                if len(points) >= limit:
                    continue
                coordinate = (
                    "eta_updates"
                    if phase == "adapt"
                    else "elbo_iteration"
                    if column == "elbo"
                    else "iteration"
                )
                x = trace.values[:, trace.columns.index(coordinate)]
                y = trace.values[:, trace.columns.index(column)]
                for index, value in zip(reversed(x), reversed(y), strict=True):
                    if not np.isfinite(index):
                        continue
                    point = (int(index), float(value))
                    if not points or points[-1][0] != point[0]:
                        points.append(point)
                    if len(points) >= limit:
                        break
            if all(len(points) >= limit for points in tails.values()):
                break
        return {task: tuple(reversed(points)) for task, points in tails.items() if points}

    def _sampling_records(self):
        if self.kind not in _SAMPLERS:
            raise ValueError("Sampling output is available only for sampler runs")
        with self._lock:
            return tuple(r for r in self._records if r["rows"])

    def iter_blocks(self):
        """Read an immutable snapshot of committed blocks, one at a time.

        Warmup blocks are labeled DataTrees, not posterior fits; posterior
        blocks are detached StanMCMC results. Works after close and while busy.
        """
        for record in self._sampling_records():
            manifest, raw = self._read_draw_fit(record)
            fit = _from_result_manifest(manifest, np.asfortranarray(raw))
            if record["phase"] == "warmup":
                yield _warmup_tree(
                    fit, record["start"], fit.metadata["settings"]["stateful_warmup"]
                )
            else:
                yield fit

    def posterior_tail(self, column, max_points=250):
        """Read bounded, one-based scalar posterior traces per original chain ID.

        Only committed posterior blocks are read, newest first. The retained
        output is bounded by max_points per chain; one whole journal block is
        decoded at a time. Works during inference and after closing the run.
        Unknown columns raise KeyError once posterior output exists.
        """
        limit = _int(max_points, "max_points", 1)
        records = [r for r in self._sampling_records() if r["phase"] == "posterior"]
        stop = sum(r["rows"] for r in records)
        remaining = limit
        pieces = []
        chain_ids = None
        shared_cache = {}
        for record in reversed(records):
            manifest, raw = self._read_draw_fit(record, shared_cache=shared_cache)
            columns = (*manifest["layout"]["diagnostics"], *manifest["layout"]["flat"])
            if column not in columns:
                raise KeyError(column)
            ids = tuple(manifest["chain_ids"])
            if chain_ids is not None and ids != chain_ids:
                raise ValueError("Inconsistent checkpoint run chain IDs")
            chain_ids = ids
            count = min(remaining, record["rows"])
            pieces.append((stop - count + 1, raw[-count:, :, columns.index(column)].copy()))
            del raw
            stop -= record["rows"]
            remaining -= count
            if not remaining:
                break
        if chain_ids is None:
            return {}
        return {
            chain: tuple(
                (start + i, float(value))
                for start, values in reversed(pieces)
                for i, value in enumerate(values[:, j])
            )
            for j, chain in enumerate(chain_ids)
        }

    def fit(self, *, include_warmup=True, coords=None, dims=None, draws_path=None):
        """Combine committed samples into a detached StanMCMC, preserving chain order.

        Requires at least one posterior block. Optionally allocate the combined
        native array on disk; each input block is loaded only once.
        """
        records = self._sampling_records()
        posterior = [r for r in records if r["phase"] == "posterior"]
        if not posterior:
            raise ValueError("No committed posterior draws")
        warmup = sum(r["rows"] for r in records if r["phase"] == "warmup") if include_warmup else 0
        count = sum(r["rows"] for r in posterior)
        selected = records if include_warmup else tuple(posterior)
        output = marker = last = None
        offset = 0
        identity = None
        shared_cache = {}
        for record in selected:
            manifest, raw = self._read_draw_fit(record, shared_cache=shared_cache)
            key = (
                manifest["layout"],
                manifest["chain_ids"],
                manifest["seed"],
                manifest["provenance"].get("model_fingerprint"),
                manifest["provenance"].get("data_fingerprint"),
            )
            if output is None:
                identity = key
                output, marker = allocate_draws((warmup + count, *raw.shape[1:]), draws_path)
            if identity != key or output.shape[1:] != raw.shape[1:]:
                raise ValueError("Inconsistent checkpoint run sampling blocks")
            output[offset : offset + len(raw)] = raw
            offset += len(raw)
            last = manifest
        last["warmup"] = warmup
        settings = last["fields"]["_inference_settings"]
        settings.update(
            iter_warmup=settings["stateful_warmup"],
            adapt=int(settings["stateful_warmup"] > 0),
            iter_sampling=count,
            save_warmup=bool(warmup),
            stateful_phase="combined",
            transition_start=selected[0]["start"],
            transition_stop=selected[-1]["start"] + selected[-1]["rows"],
        )
        last["provenance"]["settings"] = deepcopy(settings)
        fit = _from_result_manifest(last, output).set_labels(coords=coords, dims=dims)
        complete_draws(output, marker)
        return fit

    def result(self, **kwargs):
        """Combined sampler fit, or the current optimizer/ADVI/Pathfinder result."""
        if self.kind in _SAMPLERS:
            return self.fit(**kwargs)
        with self._lock:
            self._require_idle()
            return self._session.result(**kwargs)

    def close(self):
        """Stop at a committed boundary, join the job and release the writer lock."""
        with self._lock:
            if self._closed:
                return
            self._closing = True
            self.pause()
            worker = self._thread
        if worker is not None and worker is not current_thread():
            worker.join()
        with self._lock:
            if not self._closed:
                try:
                    if self._session is not None:
                        self._session.close()
                finally:
                    self._closed = True
                    self._writer.release()

    def __enter__(self):
        with self._lock:
            self._require_idle()
        return self

    def __exit__(self, *exc):
        self.close()
