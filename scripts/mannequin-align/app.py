"""Live guide for putting the mannequin back where it stood in a recorded dataset.

    .venv/bin/python scripts/mannequin-align/app.py
    .venv/bin/python scripts/mannequin-align/app.py --dataset datasets/other --port 8010
    .venv/bin/python scripts/mannequin-align/app.py --host 0.0.0.0   # open it from a tablet

Opens the ZED with the settings of nodes/dora-openarm-zed (HD720, NEURAL depth),
so it can't run next to a dataflow that holds the camera. It only reads the
camera; nothing here moves the robot.

At start it reads the first frames of every episode, finds the mannequin in
each, and takes the median of their positions as the target. Then, a few times
a second, it finds the mannequin in the live depth and shows how far to move
and turn it, in a gravity-aligned frame fixed to the robot's head camera
(see align.py): forward = away from the robot, left = the robot's left, up.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import json
import logging
import pathlib
import sys
import threading
import time

import av
import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from pyzed import sl
from scipy.spatial import cKDTree

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import align as A
import dataset as DS

HERE = pathlib.Path(__file__).parent
REPO = HERE.parent.parent
log = logging.getLogger("mannequin-align")

# Frames at the start of each episode, before the arms reach in, whose median
# depth stands for that episode.
START_FRAMES = range(10)
# Live results kept for the median shown in the UI.
SMOOTH = 7


class Reference:
    """The mannequin in the dataset: one episode's points, and where every episode had it."""

    def __init__(
        self, ds: DS.Dataset, k: A.Intrinsics, rot: np.ndarray, rng: np.random.Generator
    ):
        self.rot = rot
        segs: dict[int, A.Segmentation] = {}
        for e in sorted(ds.episodes):
            depth = DS.median_depth(ds.depth(e, START_FRAMES))
            s = A.segment(depth, k, rng)
            if s is not None:
                segs[e] = s
        if not segs:
            raise RuntimeError("no mannequin found in any episode")
        # Position of each episode's mannequin relative to the first one; then
        # the episode nearest the median becomes the reference cloud, so that
        # every live match starts from a typical view.
        first = next(iter(segs))
        pos = self._positions(segs, segs[first], rng)
        median = np.median(np.array(list(pos.values())), axis=0)
        self.episode = min(
            pos, key=lambda e: np.linalg.norm((pos[e] - median) * [100, 100, 100, 1])
        )
        seg = segs[self.episode]
        self.positions = self._positions(
            segs, seg, rng
        )  # episode -> (fwd, left, up m, yaw deg)
        self.target = np.median(np.array(list(self.positions.values())), axis=0)
        self.points = seg.points
        self.mask = seg.mask
        self.wall = seg.wall
        self.tree = cKDTree(seg.points @ rot.T)
        self.normals = A.normals(self.tree.data, self.tree)
        log.info(
            "reference episode %d, target %s, %d episodes",
            self.episode,
            self.target,
            len(segs),
        )

    def _positions(self, segs, ref: A.Segmentation, rng) -> dict[int, np.ndarray]:
        tree = cKDTree(ref.points @ self.rot.T)
        nrm = A.normals(tree.data, tree)
        out = {}
        for e, s in segs.items():
            a = A.align(s.points, tree, nrm, self.rot, rng)
            # align() gives the move onto the reference; the episode's own
            # position relative to the reference is the opposite.
            out[e] = np.r_[-a.move, -a.yaw_deg]
        return out


def reference_image(root: pathlib.Path, ds: DS.Dataset, episode: int) -> bytes | None:
    """JPEG of the head_left frame at the start of `episode`, or None if it can't be decoded."""
    import pyarrow.parquet as pq

    key = "observation.images.head_left"
    try:
        for p in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
            t = pq.read_table(p).to_pylist()
            for row in t:
                if row["episode_index"] != episode:
                    continue
                path = (
                    root
                    / f"videos/{key}/chunk-{row[f'videos/{key}/chunk_index']:03d}/file-{row[f'videos/{key}/file_index']:03d}.mp4"
                )
                ts = row[f"videos/{key}/from_timestamp"]
                with av.open(str(path)) as c:
                    stream = c.streams.video[0]
                    c.seek(int(ts / stream.time_base), stream=stream, backward=True)
                    for frame in c.decode(stream):
                        if frame.time is not None and frame.time + 1e-3 >= ts:
                            img = cv2.resize(
                                frame.to_ndarray(format="bgr24"), (640, 360)
                            )
                            return cv2.imencode(
                                ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80]
                            )[1].tobytes()
    except Exception:
        log.exception("reference image")
    return None


class Tracker:
    """Grabs the ZED, finds the mannequin and keeps the latest state for the UI."""

    def __init__(self, args):
        self.args = args
        self.state: dict = {"phase": "starting", "message": "ZED を開いています"}
        self.ref_jpeg: bytes | None = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def set(self, **kw):
        with self.lock:
            self.state = {**self.state, **kw}

    def get(self) -> dict:
        with self.lock:
            return dict(self.state)

    def _open(self) -> sl.Camera:
        cam = sl.Camera()
        p = sl.InitParameters()
        if self.args.serial:
            p.set_from_serial_number(self.args.serial)
        p.camera_resolution = sl.RESOLUTION.HD720
        p.camera_fps = 30
        p.depth_mode = sl.DEPTH_MODE.NEURAL
        p.coordinate_units = sl.UNIT.MILLIMETER
        p.depth_minimum_distance = 100
        p.depth_maximum_distance = 3000
        p.depth_stabilization = 0
        err = cam.open(p)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(
                f"ZED を開けません ({err})。dataflow が動いていないか、ZED が CPU 直結の USB ポートに挿さっているか確認してください。"
            )
        return cam

    def _run(self):
        try:
            self._loop()
        except Exception as e:
            log.exception("tracker")
            self.set(phase="error", message=str(e))

    def _loop(self):
        rng = np.random.default_rng(0)
        cam = self._open()
        try:
            calib = cam.get_camera_information().camera_configuration.calibration_parameters.left_cam
            k = A.Intrinsics(calib.fx, calib.fy, calib.cx, calib.cy)
            runtime = sl.RuntimeParameters()
            runtime.confidence_threshold = 95
            runtime.texture_confidence_threshold = 100
            runtime.enable_fill_mode = False

            # Gravity from a second of accelerometer at rest.
            self.set(
                phase="starting",
                message="重力方向を測っています（ロボットを動かさないでください）",
            )
            sensors, acc = sl.SensorsData(), []
            while len(acc) < 30:
                if cam.grab(runtime) == sl.ERROR_CODE.SUCCESS:
                    cam.get_sensors_data(sensors, sl.TIME_REFERENCE.IMAGE)
                    acc.append(sensors.get_imu_data().get_linear_acceleration())
            rot = A.gravity_frame(np.mean(acc, axis=0))
            # How far the optical axis looks below the horizontal.
            pitch = float(np.degrees(np.arcsin(np.clip(-rot[2, 2], -1, 1))))

            self.set(
                phase="starting",
                message="データセットからマネキンの位置を読み込んでいます（20 秒ほど）",
            )
            ds = DS.Dataset(self.args.dataset)
            ref = Reference(ds, k, rot, rng)
            self.ref_jpeg = reference_image(self.args.dataset, ds, ref.episode)
            spread = np.array(list(ref.positions.values()))
            self.set(
                phase="running",
                message="",
                dataset=str(
                    self.args.dataset.relative_to(REPO)
                    if self.args.dataset.is_relative_to(REPO)
                    else self.args.dataset
                ),
                reference_episode=int(ref.episode),
                episodes={
                    int(e): [round(float(v), 4) for v in p]
                    for e, p in ref.positions.items()
                },
                target=[round(float(v), 4) for v in ref.target],
                spread_cm=[round(float(v), 2) for v in spread[:, :3].std(axis=0) * 100],
                spread_yaw_deg=round(float(spread[:, 3].std()), 2),
                camera_pitch_deg=round(pitch, 1),
                tolerance_cm=self.args.tolerance_cm,
                tolerance_deg=self.args.tolerance_deg,
            )

            history: collections.deque = collections.deque(maxlen=SMOOTH)
            depth, image = sl.Mat(), sl.Mat()
            ref_mask = cv2.resize(
                ref.mask.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST
            )
            ref_contours, _ = cv2.findContours(
                ref_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            last = time.monotonic()
            while not self.stop.is_set():
                if cam.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                    continue
                cam.retrieve_measure(depth, sl.MEASURE.DEPTH_U16_MM)
                cam.retrieve_image(image, sl.VIEW.LEFT)
                d = depth.get_data().copy()
                frame = cv2.resize(image.get_data()[:, :, :3], (640, 360))
                seg = A.segment(d, k, rng)
                found = seg is not None
                if found:
                    a = A.align(seg.points, ref.tree, ref.normals, rot, rng)
                    # Live position relative to the reference cloud, then the
                    # move from there to the target.
                    live = np.r_[-a.move, -a.yaw_deg]
                    history.append((live, a.rms_mm, a.overlap))
                    m = cv2.resize(
                        seg.mask.astype(np.uint8),
                        (640, 360),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    contours, _ = cv2.findContours(
                        m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(frame, contours, -1, (80, 220, 80), 2)
                else:
                    history.clear()
                cv2.drawContours(frame, ref_contours, -1, (255, 60, 255), 2)
                jpeg = base64.b64encode(
                    cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]
                ).decode()

                now = time.monotonic()
                fps, last = 1.0 / max(now - last, 1e-6), now
                update = {
                    "image": jpeg,
                    "fps": round(fps, 1),
                    "found": found,
                    "time": time.time(),
                }
                if history:
                    live = np.median(np.array([h[0] for h in history]), axis=0)
                    move = ref.target - live
                    update.update(
                        live=[round(float(v), 4) for v in live],
                        move_cm=[round(float(v) * 100, 2) for v in move[:3]],
                        turn_deg=round(float(move[3]), 2),
                        jitter_cm=round(
                            float(
                                np.array([h[0][:3] for h in history]).std(axis=0).max()
                                * 100
                            ),
                            2,
                        ),
                        rms_mm=round(float(np.median([h[1] for h in history])), 1),
                        overlap=round(float(np.median([h[2] for h in history])), 2),
                    )
                    # The wall doesn't move: if it did, the robot or its head did.
                    if (
                        seg is not None
                        and seg.wall is not None
                        and ref.wall is not None
                    ):
                        update["wall_shift_cm"] = round(
                            (seg.wall.offset - ref.wall.offset) * 100, 1
                        )
                        update["wall_angle_deg"] = round(
                            float(
                                np.degrees(
                                    np.arccos(
                                        np.clip(
                                            abs(seg.wall.normal @ ref.wall.normal),
                                            -1,
                                            1,
                                        )
                                    )
                                )
                            ),
                            1,
                        )
                self.set(**update)
        finally:
            cam.close()


def make_app(tracker: Tracker) -> FastAPI:
    app = FastAPI()
    page = (HERE / "index.html").read_text(encoding="utf-8")

    @app.get("/")
    def index():
        return HTMLResponse(page)

    @app.get("/reference.jpg")
    def reference():
        if tracker.ref_jpeg is None:
            return Response(status_code=404)
        return Response(
            tracker.ref_jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        sent = None
        try:
            while True:
                state = tracker.get()
                if state.get("time") != sent or state.get("phase") != "running":
                    sent = state.get("time")
                    await sock.send_text(json.dumps(state))
                await asyncio.sleep(0.05)
        except WebSocketDisconnect:
            pass

    return app


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dataset",
        type=pathlib.Path,
        default=REPO / "datasets" / "webxr-pedestal-zed-lerobot-curated",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument(
        "--serial", type=int, default=0, help="ZED serial number; 0 opens the first one"
    )
    parser.add_argument(
        "--tolerance-cm",
        type=float,
        default=0.5,
        help="shown as aligned within this (default 0.5)",
    )
    parser.add_argument(
        "--tolerance-deg",
        type=float,
        default=1.0,
        help="shown as aligned within this (default 1.0)",
    )
    args = parser.parse_args()
    args.dataset = args.dataset.resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")

    tracker = Tracker(args)
    tracker.thread.start()
    print(
        f"Open http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}/",
        flush=True,
    )
    try:
        uvicorn.run(
            make_app(tracker), host=args.host, port=args.port, log_level="warning"
        )
    finally:
        tracker.stop.set()
        tracker.thread.join(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
