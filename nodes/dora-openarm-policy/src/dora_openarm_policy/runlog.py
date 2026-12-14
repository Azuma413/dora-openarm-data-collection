"""Record every policy run (Start .. stop) so it can be looked at afterwards.

One directory per run under ``out/policy-runs/<date>-<time>-run<N>/``:

  meta.json          checkpoint, settings, bbox, placement target, why it ended
  inferences.jsonl   per chunk: observation time, measured state16, the chunk (30 x 16),
                     bbox, steering in use, latency, image file names
  joints.jsonl       at up to 50 Hz: measured state16, measured torque16 when the arm
                     sends it, and the target sent to the gate (16)
  events.jsonl       the node's log lines while the run lasted
  head/NNNNN.jpg     head_left as the policy saw it, at every chunk (the camera's JPEG)
  wrist/NNNNN.jpg    wrist_right likewise
  depth/NNNNN.png    head depth (16-bit mm), at most twice a second

Files are written by a thread of their own so the dora loop never waits on the disk.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import numpy as np

JOINT_HZ = 50.0
DEPTH_HZ = 2.0


def _list(a) -> list | None:
    if a is None:
        return None
    return np.round(np.asarray(a, dtype=float), 5).tolist()


class RunLog:
    def __init__(self, root: Path, enabled: bool = True) -> None:
        self.root = Path(root)
        self.enabled = enabled
        self.dir: Path | None = None
        self._q: queue.Queue = queue.Queue(maxsize=2000)
        self._n = 0
        self._joints_t = 0.0
        self._depth_t = 0.0
        self.dropped = 0
        if enabled:
            threading.Thread(target=self._writer, daemon=True).start()

    # -- called from the node ----------------------------------------------------

    def start(self, run_id: int, meta: dict) -> Path | None:
        if not self.enabled:
            return None
        self.dir = self.root / f"{time.strftime('%Y%m%d-%H%M%S')}-run{run_id}"
        self._n = 0
        self._joints_t = self._depth_t = 0.0
        self._put(("mkdir", self.dir, None))
        self._put(("json", self.dir / "meta.json", {**meta, "started": time.time()}))
        return self.dir

    def stop(self, extra: dict) -> None:
        if self.dir is None:
            return
        self._put(("merge", self.dir / "meta.json", {**extra, "ended": time.time(), "dropped": self.dropped}))
        self.dir = None

    def inference(self, record: dict, head_jpeg: bytes | None, wrist_jpeg: bytes | None, depth_png: bytes | None) -> None:
        if self.dir is None:
            return
        n = self._n
        self._n += 1
        rec = dict(record)
        if head_jpeg:
            rec["head"] = f"head/{n:05d}.jpg"
            self._put(("bytes", self.dir / rec["head"], head_jpeg))
        if wrist_jpeg:
            rec["wrist"] = f"wrist/{n:05d}.jpg"
            self._put(("bytes", self.dir / rec["wrist"], wrist_jpeg))
        now = time.monotonic()
        if depth_png and now - self._depth_t >= 1.0 / DEPTH_HZ:
            self._depth_t = now
            rec["depth"] = f"depth/{n:05d}.png"
            self._put(("bytes", self.dir / rec["depth"], depth_png))
        self._put(("line", self.dir / "inferences.jsonl", rec))

    def joints(self, now: float, state16, torque16, target16) -> None:
        if self.dir is None or now - self._joints_t < 1.0 / JOINT_HZ:
            return
        self._joints_t = now
        self._put(("line", self.dir / "joints.jsonl",
                   {"t": round(now, 4), "state": _list(state16), "torque": _list(torque16), "target": _list(target16)}))

    def event(self, line: str) -> None:
        if self.dir is not None:
            self._put(("line", self.dir / "events.jsonl", {"t": round(time.monotonic(), 4), "msg": line}))

    # -- the writer thread -------------------------------------------------------

    def _put(self, item) -> None:
        try:
            self._q.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def _writer(self) -> None:
        files: dict[Path, object] = {}
        while True:
            item = self._q.get()
            try:
                kind, path, data = item
                if kind == "mkdir":
                    for f in files.values():
                        f.close()
                    files.clear()
                    for sub in ("head", "wrist", "depth"):
                        (path / sub).mkdir(parents=True, exist_ok=True)
                elif kind == "json":
                    path.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
                elif kind == "merge":
                    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
                    path.write_text(json.dumps({**old, **data}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
                    for f in files.values():
                        f.close()
                    files.clear()
                elif kind == "bytes":
                    path.write_bytes(data)
                elif kind == "line":
                    f = files.get(path)
                    if f is None:
                        f = files[path] = open(path, "a", encoding="utf-8")  # noqa: SIM115 - kept open for the run
                    f.write(json.dumps(data, ensure_ascii=False, default=str) + "\n")
                    f.flush()
            except Exception as error:  # noqa: BLE001 - recording must never stop the robot
                print(f"[dora-openarm-policy] run log: {type(error).__name__}: {error}", flush=True)
