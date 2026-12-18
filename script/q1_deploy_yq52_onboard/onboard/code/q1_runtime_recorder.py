"""Asynchronous off-GIL Q1 runtime recorder for synchronized 500Hz/50Hz deployment traces."""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import pickle
import platform
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


class Q1RuntimeRecorder:
    """Write deployment streams in a separate OS process without blocking or GIL-starving the 500 Hz loop."""

    STREAMS = ("fgp", "vr_3pt", "pico_tracker", "state_500hz", "command_500hz", "policy_50hz")

    def __init__(self, directory: Path, metadata: dict[str, Any], *, queue_size: int = 50000,
                 skip_streams: tuple[str, ...] = ()):
        self.directory = Path(directory)
        self.metadata = _json_value(metadata)
        self.skip_streams = tuple(skip_streams)
        self.queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue(maxsize=queue_size)
        self.dropped = Counter()
        self.written = Counter()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.proc: subprocess.Popen | None = None
        self.files: dict[str, Any] = {}

    def start(self) -> None:
        if self.thread is not None:
            return
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "session.json").write_text(
            json.dumps(
                {
                    **self.metadata,
                    "started_unix_ns": time.time_ns(),
                    "streams": {name: f"{name}.jsonl" for name in self.STREAMS},
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(self.directory)]
        if self.skip_streams:
            cmd.extend(["--skip-streams", ",".join(self.skip_streams)])
        if platform.machine() == "aarch64" and (os.cpu_count() or 0) >= 8 and shutil.which("taskset"):
            cmd = ["taskset", "-c", "3", *cmd]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            bufsize=1 << 20,
        )
        self.thread = threading.Thread(target=self._run, name="q1_runtime_recorder", daemon=True)
        self.thread.start()

    def record(self, stream: str, payload: dict[str, Any]) -> None:
        if stream not in self.STREAMS or self.thread is None:
            return
        shallow = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in payload.items()}
        item = {"recorded_monotonic_ns": time.monotonic_ns(), **shallow}
        try:
            self.queue.put_nowait((stream, item))
        except queue.Full:
            self.dropped[stream] += 1

    def close(self, *, stop_reason: str | None = None) -> None:
        if self.thread is None:
            return
        self.queue.put(None)
        self.thread.join(timeout=10.0)
        if self.proc is not None:
            try:
                if self.proc.stdin is not None and not self.proc.stdin.closed:
                    self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None
        summary = {
            "closed_unix_ns": time.time_ns(),
            "stop_reason": stop_reason,
            "written": dict(self.written),
            "dropped": dict(self.dropped),
            "queue_unfinished_tasks": self.queue.unfinished_tasks,
        }
        (self.directory / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        self.thread = None

    def _run(self) -> None:
        if platform.machine() == "aarch64":
            try:
                os.sched_setaffinity(0, {3})
            except (AttributeError, OSError, PermissionError):
                pass
            try:
                os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
            except (AttributeError, OSError, PermissionError):
                pass
        assert self.proc is not None and self.proc.stdin is not None
        pipe = self.proc.stdin
        pack = struct.Struct("<I").pack
        try:
            while True:
                item = self.queue.get()
                if item is None:
                    self.queue.task_done()
                    return
                batch = [item]
                stop_after = False
                for _ in range(31):
                    try:
                        nxt = self.queue.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        stop_after = True
                        break
                    batch.append(nxt)
                try:
                    raw = pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL)
                    pipe.write(pack(len(raw)))
                    pipe.write(raw)
                    pipe.flush()
                    for stream, _ in batch:
                        self.written[stream] += 1
                finally:
                    for _ in range(len(batch) + (1 if stop_after else 0)):
                        self.queue.task_done()
                if stop_after:
                    return
        finally:
            try:
                pipe.flush()
                pipe.close()
            except OSError:
                pass


def _worker_main(directory: Path, skip_streams: set[str] | None = None) -> int:
    if platform.machine() == "aarch64":
        try:
            os.sched_setaffinity(0, {3})
        except (AttributeError, OSError, PermissionError):
            pass
        try:
            os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
        except (AttributeError, OSError, PermissionError):
            pass
    skip = skip_streams or set()
    streams = [name for name in Q1RuntimeRecorder.STREAMS if name not in skip]
    files = {
        name: (directory / f"{name}.jsonl").open("w", encoding="utf-8", buffering=1 << 20)
        for name in streams
    }
    stdin = sys.stdin.buffer
    unpack = struct.Struct("<I").unpack
    try:
        while True:
            hdr = stdin.read(4)
            if not hdr or len(hdr) < 4:
                break
            (sz,) = unpack(hdr)
            raw = stdin.read(sz)
            if not raw or len(raw) < sz:
                break
            batch = pickle.loads(raw)
            for stream, payload in batch:
                files[stream].write(
                    json.dumps(payload, default=_json_default, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
    finally:
        for handle in files.values():
            handle.close()
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        skip: set[str] = set()
        if len(sys.argv) >= 5 and sys.argv[3] == "--skip-streams":
            skip = {s for s in sys.argv[4].split(",") if s}
        raise SystemExit(_worker_main(Path(sys.argv[2]), skip))
