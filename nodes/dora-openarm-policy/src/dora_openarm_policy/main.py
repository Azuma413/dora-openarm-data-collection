"""Dora node ``dora-openarm-policy``: a learned policy between the IK and the gate.

It sits where the gate's ``position_*`` inputs are. Until the operator starts the
policy it forwards the IK's output unchanged, so the clutch runs the left arm's
intro (turn, open, wait, close, turn back) and holds both arms as in data
collection. Then the policy drives both arms with 30-step joint chunks, re-planned
every --execute-steps, conditioned on the bbox the operator drags on head_left in
the browser UI (http://localhost:8010 by default). The gate stays in the loop:
joint ranges, speed caps and jump checks apply to the policy as to the operator.

Inputs:
  tick                      leader tick (250 Hz)
  ik_right/left             QPOS8 from the IK (what the clutch asks for)
  cmd_right/left            QPOS8 the gate sends to the robot (where Stop holds)
  state_right/left          STATE8 measured joints (policy state; start_epoch)
  camera_head_left          JPEG, ZED left (policy input, UI view)
  camera_wrist_right        JPEG (policy input)
  camera_head_depth         16-bit PNG, mm, aligned with head_left (PLACE_GUIDE /
                            RIGHT_START: the bbox projected onto the back, place.py)
  command                   ui/command; "success"/"fail"/"cancel" while the policy
                            has the arms first ease them back, then go to the clutch
  gate_state, clutch_state  JSON, shown in the UI and checked before/while running

Outputs:
  position_right/left       QPOS8 to the gate
  clutch_control            the clutch's control: ui/command, plus "proceed" (the
                            patch is in the gripper) and "cancel" (go back and run
                            the intro again) from the UI

The policy stops by itself (holds) when the gate stops following (any state but
engaged), when a camera or the arm state goes stale, or when inference fails.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa

from dora_openarm_policy import web
from dora_openarm_policy.controller import (
    PASSTHROUGH,
    RETREATED,
    RETREATING,
    RUNNING,
    SIDES,
    STOPPED,
    Controller,
    ControllerParams,
)
from dora_openarm_policy.diagnostics import StallMonitor
from dora_openarm_policy.lift import LiftParams, LiftPlan, PressDetector, lift_reward
from dora_openarm_policy.place import (
    FINGERTIP_LOCAL,
    PRESS_OFFSET,
    ContactDetector,
    HeadCamera,
    PlaceParams,
    PlaceTarget,
    RightStartParams,
    RightStartPlan,
    aligned_previous,
    combine,
    consistency_reward,
    make_target,
    place_reward,
    right_start_reward,
    stroke_reward,
)
from dora_openarm_policy.model import BBOX_REF, decode_image
from dora_openarm_policy.press import FailureDetector, PressControl, PressParams, retreat_target
from dora_openarm_policy.runlog import RunLog

QPOS_TYPE = pa.struct({"qpos": pa.list_(pa.float32())})
def smooth_steered(chunk: np.ndarray, sigma_steps: float = 3.0) -> np.ndarray:
    """A steered chunk with its arm joints low-passed along time (Gaussian, sigma 0.1 s).

    Steering leaves small wiggles a few steps long in the chunks: on the robot the left
    arm's commands shook about twice as much as unsteered (0.41-0.50 vs 0.13-0.15 deg
    of sub-0.2 s motion); this brings them back to 0.16 deg (recorded chunks replayed).
    The grippers are left as they are."""
    from scipy.ndimage import gaussian_filter1d

    out = np.array(chunk, dtype=np.float64, copy=True)
    arms = np.r_[0:7, 8:15]
    out[:, arms] = gaussian_filter1d(out[:, arms], sigma_steps, axis=0, mode="nearest")
    return out


# Steered chunks leave the first steps (being played while the next is computed) alone
# and pull harder toward the end, as the left arm's placement does.
PLACE_WEIGHTS = np.r_[np.zeros(15), np.linspace(0.2, 1.0, 15)]
STROKE_WEIGHTS = np.r_[np.zeros(10), np.linspace(0.2, 1.0, 20)]
EPISODE_END_COMMANDS = frozenset({"success", "fail", "cancel"})
CAMERAS = {"camera_head_left": "head_left", "camera_wrist_right": "wrist_right"}
# Not a policy input: only the placement guidance reads it, so the policy starts without it.
DEPTH_INPUT = "camera_head_depth"
# Clutch states in which the intro still has the arm.
INTRO_STATES = frozenset({"setup", "waiting"})
# How long after the intro ends or the arms stop head_left is frozen for the UI.
SNAPSHOT_SETTLE_S = 0.5
# The back's normal (toward the robot, arm_origin) when no target was made: the one
# the head depth gave at the mannequin's back (run 20261214-224028).
DEFAULT_BACK_NORMAL = np.array([-0.86, 0.02, 0.51]) / np.linalg.norm([-0.86, 0.02, 0.51])
# The right arm goes back to where the episode started before a retry if its wrist is
# farther than this from there.
RIGHT_HOME_M = 0.02


def load_left_limits(path: str, margin: float = 0.05) -> tuple[np.ndarray, np.ndarray] | None:
    """The left arm's J1-J7 range from the gate's joint_limits.yaml, ``margin`` inside
    (the gate's limit_margin), or None without the file."""
    try:
        import yaml

        with open(path, encoding="utf-8") as f:
            ranges = np.asarray(yaml.safe_load(f)["joint_limits"]["left"], float)[:7]
    except Exception:  # noqa: BLE001 - the gate still clamps; the IK just does not know
        return None
    return ranges[:, 0] + margin, ranges[:, 1] - margin


POLICY_NAMES = {"small_flow": "small flow", "molmoact2": "MolmoAct2", "pi05": "pi0.5"}


def qpos_array(q: np.ndarray) -> pa.Array:
    return pa.array([{"qpos": np.asarray(q, np.float32)}], type=QPOS_TYPE)


def values(value: pa.Array, key: str) -> np.ndarray:
    if pa.types.is_struct(value.type):
        value = value.field(key)[0].values
    return np.asarray(value.to_numpy(zero_copy_only=False), dtype=np.float64)


def motor_faults(value: pa.Array) -> list[str]:
    """Motors that are not driving the arm, from dora-openarm's motor_status.

    The same rule as the gate's state_faults: anything but ENABLED/DISABLED (SILENT,
    OVERCURRENT, ...), and DISABLED while other motors are ENABLED (a motor that
    restarted mid-run and holds no torque until the arm is stopped and started).
    """
    try:
        if not pa.types.is_struct(value.type) or "motor_status" not in value.type.names:
            return []
        statuses = list(value.field("motor_status")[0].as_py() or [])
    except Exception:  # noqa: BLE001 - nothing to judge by
        return []
    names = [f"J{i + 1}" if i < 7 else "gripper" for i in range(len(statuses))]
    faults = [f"{n}={s}" for n, s in zip(names, statuses) if s not in ("ENABLED", "DISABLED")]
    if "ENABLED" in statuses:
        faults += [f"{n}=DISABLED" for n, s in zip(names, statuses) if s == "DISABLED"]
    return faults


def start_epoch(metadata: Any) -> int | None:
    value = dict(metadata or {}).get("start_epoch")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class _Camera:
    __slots__ = ("data", "encoding", "height", "t", "width")

    def __init__(self, data: bytes, encoding: str, width: Any, height: Any, t: float) -> None:
        self.data, self.encoding, self.width, self.height, self.t = data, encoding, width, height, t


class PolicyNode:
    def __init__(self, args: argparse.Namespace, shared: web.Shared, send, log=None) -> None:
        self.args = args
        self.shared = shared
        self.send = send
        self._log_lines: collections.deque[str] = collections.deque(maxlen=40)
        self._print = log or (lambda m: print(m, file=sys.stderr, flush=True))
        self.ctl = Controller(ControllerParams(return_speed=args.return_speed, blend_s=args.blend_s))
        self.replan_s = args.execute_steps / 30.0
        self.ctl.speed = args.speed
        self.lock = threading.Lock()  # cameras, state, bbox for the inference thread
        self.cams: dict[str, _Camera] = {}
        self.state: dict[str, tuple[np.ndarray, float]] = {}
        self.epochs: dict[str, int] = {}
        self.bbox: list[float] | None = None  # normalized x1, y1, x2, y2
        self.gate_state: dict[str, Any] = {}
        self.clutch_state: dict[str, Any] = {}
        self.motor_faults: dict[str, list[str]] = {}
        self.presets_status: list[dict] = []
        self._vad_onsets = None
        self._vad_logged = 0.0
        # Once a second while running: is a stall the policy or the arm? (diagnostics.py)
        self.stall = StallMonitor()
        self.state_extra: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.diag: dict[str, dict] = {}
        self._diag_t = 0.0
        # Lifting the left arm off the patch once the right holds it (lift.py, VLS).
        self.lift_params = LiftParams(
            height_m=args.lift_height, duration_s=args.lift_duration, guidance=args.lift_guidance
        )
        self.lift_auto = args.lift_auto
        self.press = PressDetector(self.lift_params)
        self.fk = None  # ArmFK, made with the small flow policy
        self.lift_plan: LiftPlan | None = None
        self.lift_run: int | None = None  # the run that already lifted once
        self.lift_last: dict | None = None
        self.wrists: dict[str, np.ndarray] | None = None
        self._wrists_t = 0.0
        # Placing the patch at the bbox and starting the right arm once it is placed
        # (place.py, VLS). The target is made from the head depth when a run starts.
        self.place_params = PlaceParams(guidance=args.place_guidance, top_frac=args.place_top_frac)
        self.right_params = RightStartParams(guidance=args.right_start_guidance)
        self.head_cam: HeadCamera | None = None
        if args.place_guide or args.right_start:
            try:
                self.head_cam = HeadCamera.load(Path(args.head_camera))
            except Exception as error:  # noqa: BLE001 - both guidances off, the policy runs as before
                self.log(f"placement and right start off: no head camera pose ({type(error).__name__}: {error})")
        self.depth_meta: dict = {}
        self.place_target: PlaceTarget | None = None
        self.place_error: str | None = None
        self._place_tried = 0.0
        self.contact = ContactDetector(self.place_params)
        self.contact_at: float | None = None  # when the left fingertips reached the back, this run
        self.place_lined = False  # lined up in front of the target: now press it
        # Where the left fingertips touched the back (the patch's top edge): the right
        # hand's strokes are kept below it (stroke_reward).
        self.patch_anchor: np.ndarray | None = None
        self._lift_t0: float | None = None  # when this run's left-arm lift started
        self._auto_ended = False
        self._touch_since: float | None = None  # on the back (before lining up) since
        self.right_plan: RightStartPlan | None = None
        self.right_run: int | None = None
        self.right_last: dict | None = None
        # The last chunk sent and its observation time: steering keeps the next one on it.
        self._prev_chunk: np.ndarray | None = None
        self._prev_t: float | None = None
        self._replan_now = threading.Event()
        self.policy = None
        self.policy_error: str | None = None
        self.policy_info: dict[str, Any] = {}
        self.results: queue.Queue = queue.Queue()
        self.infer: dict[str, Any] = {"count": 0}
        self._test = threading.Event()
        self.done = threading.Event()
        self._run_started = 0.0
        self._last_status = 0.0
        self._mode_seen = self.ctl.mode
        # (when, label): freeze head_left for the UI then, once the arms have settled.
        self._snapshot_due: tuple[float, str] | None = None
        self.snapshot: dict[str, Any] | None = None
        # Every run is recorded (runlog.py): images, depth, chunks, joints, torques.
        self.runlog = RunLog(Path(args.run_log_dir), enabled=args.run_log)
        self._steer_kind: str | None = None
        # The left arm's press into the back (press.py), added to every running target.
        self.press_ctl = PressControl(PressParams(gap_m=args.press_gap))
        self.ctl.adjust = self._adjust
        # Before the right hand presses: placement failures, and the retreat-and-retry
        # that both they and a changed bbox (intervention) lead to.
        self.failure = FailureDetector()
        self.left_limits = load_left_limits(args.joint_limits)
        self._episode = False  # from Start after the intro until back with the clutch
        self._episode_pressed = False  # the right hand has held the patch this episode
        self._episode_home: np.ndarray | None = None  # the gate's command at the episode's Start
        self._episode_depth: tuple | None = None  # (head depth, its metadata) at that Start
        self._recoveries = 0
        self._start_after_retreat = False
        self._retreat_on_start: str | None = None  # a bbox changed while stopped
        self.recovery_last: dict | None = None
        # For the UI: the current chunk's fingertip path on head_left, and the left
        # press's force over the last 30 s (10 Hz).
        self._viz_traj: dict | None = None
        self._force_hist: collections.deque = collections.deque(maxlen=300)
        self._force_t0 = time.monotonic()

    # -- logging ------------------------------------------------------------

    def log(self, message: str) -> None:
        self._print(f"[dora-openarm-policy] {message}")
        self._log_lines.append(time.strftime("%H:%M:%S ") + message)
        runlog = getattr(self, "runlog", None)
        if runlog is not None:
            runlog.event(message)

    # -- policy loading and inference (threads) -----------------------------

    def load_policy(self) -> None:
        try:
            t0 = time.monotonic()
            if self.args.policy == "molmoact2":
                from dora_openarm_policy.model import MolmoAct2Runner

                checkpoint = self.args.molmoact2_checkpoint
                policy = MolmoAct2Runner(
                    Path(checkpoint), Path(self.args.molmoact2_experiments), steps=self.args.flow_steps
                )
            elif self.args.policy == "pi05":
                from dora_openarm_policy.model import Pi05Runner

                checkpoint = self.args.pi05_checkpoint
                policy = Pi05Runner(
                    Path(checkpoint),
                    Path(self.args.pi05_dir),
                    steps=self.args.flow_steps,
                    precision=self.args.pi05_precision,
                    history_rate_hz=self.args.history_rate,
                )
                self._make_fk()
            else:
                from dora_openarm_policy.model import Policy

                checkpoint = self.args.checkpoint
                policy = Policy(Path(checkpoint), Path(self.args.small_flow), steps=self.args.flow_steps)
                self._make_fk()
            warm = policy.warm_up()
            if getattr(policy, "uses_history", False):
                policy.reset_history()  # the warm-up's states are not the robot's
            self.policy_info = {
                "name": POLICY_NAMES[self.args.policy],
                "checkpoint": str(checkpoint),
                "trained_steps": policy.step_trained,
                "horizon": policy.horizon,
                "load_s": round(time.monotonic() - t0, 1),
                "warm_ms": round(warm * 1000, 1),
            }
            self.policy = policy
            self.log(
                f"policy loaded: {self.policy_info['name']} {checkpoint} ({policy.step_trained}), "
                f"{warm * 1000:.0f} ms per inference"
            )
        except Exception as error:  # noqa: BLE001 - shown in the UI, the node keeps passing through
            self.policy_error = f"{type(error).__name__}: {error}"
            self.log(f"policy failed to load: {self.policy_error}")
            traceback.print_exc()

    def _make_fk(self) -> None:
        try:
            from dora_openarm_policy.lift import ArmFK

            self.fk = ArmFK()
        except Exception as error:  # noqa: BLE001 - lifting off; the policy runs as before
            self.log(f"left-arm lift off: no forward kinematics ({type(error).__name__}: {error})")

    def _bbox_px(self, bbox: list[float]) -> np.ndarray:
        return np.array(
            [bbox[0] * BBOX_REF[0], bbox[1] * BBOX_REF[1], bbox[2] * BBOX_REF[0], bbox[3] * BBOX_REF[1]],
            np.float32,
        )

    def _snapshot(self):
        with self.lock:
            head = self.cams.get("head_left")
            wrist = self.cams.get("wrist_right")
            bbox = list(self.bbox) if self.bbox else None
            state = [self.state.get(s) for s in SIDES]
        if head is None or wrist is None or bbox is None or any(s is None for s in state):
            return None
        state16 = np.concatenate([state[0][0][:8], state[1][0][:8]])
        return head, wrist, bbox, state16

    def infer_loop(self) -> None:
        last_run: int | None = None
        last_obs = 0.0
        last_preview = 0.0
        while not self.done.is_set():
            if self.policy is None:
                time.sleep(0.05)
                continue
            now = time.monotonic()
            mode, run_id = self.ctl.mode, self.ctl.run_id
            due = mode == RUNNING and (
                run_id != last_run or now - last_obs >= self.replan_s or self._replan_now.is_set()
            )
            test = not due and self._test.is_set()
            if not due and not test:
                if now - last_preview > 0.5:
                    last_preview = now
                    self._preview()
                time.sleep(0.002)
                continue
            snap = self._snapshot()
            if snap is None:
                if test:
                    self._test.clear()
                    self.results.put(("test_error", "no camera image, arm state or bbox yet"))
                time.sleep(0.01)
                continue
            head_cam, wrist_cam, bbox, state16 = snap
            t_obs = time.monotonic()
            try:
                head = decode_image(head_cam.data, head_cam.encoding, head_cam.width, head_cam.height)
                wrist = decode_image(wrist_cam.data, wrist_cam.encoding, wrist_cam.width, wrist_cam.height)
                bbox_px = self._bbox_px(bbox)
                if due:
                    self._replan_now.clear()
                    if run_id != last_run:
                        self._prev_chunk, self._prev_t = None, None
                steer = self._steering(t_obs) if due else {}
                if getattr(self.policy, "uses_history", False):
                    steer["t_obs"] = t_obs
                chunk = self.policy.predict(head, wrist, state16, bbox_px, seed=self.args.seed, **steer)
                if "reward" in steer:
                    chunk = smooth_steered(chunk)
            except Exception as error:  # noqa: BLE001 - reported, and the policy stops
                traceback.print_exc()
                self._test.clear()
                self.results.put(("error", f"{type(error).__name__}: {error}", run_id))
                last_run, last_obs = run_id, time.monotonic()
                continue
            latency = time.monotonic() - t_obs
            info = self._chunk_info(chunk, state16, latency, t_obs - min(head_cam.t, wrist_cam.t))
            if due:
                self.results.put(("chunk", chunk, t_obs, run_id, info))
                last_run, last_obs = run_id, t_obs
                self._prev_chunk, self._prev_t = np.asarray(chunk, np.float64), t_obs
                self._record_inference(run_id, t_obs, state16, chunk, bbox_px, info, head_cam, wrist_cam)
            else:
                self._test.clear()
                self.results.put(("test", info))
            self._store_view(head, wrist, bbox_px)
            last_preview = time.monotonic()

    def _record_inference(self, run_id, t_obs, state16, chunk, bbox_px, info, head_cam, wrist_cam) -> None:
        with self.lock:
            depth = self.cams.get("head_depth")
        jpeg = lambda c: c.data if c is not None and str(c.encoding).lower() in ("jpeg", "jpg") else None  # noqa: E731
        self.runlog.inference(
            {
                "t": round(t_obs, 4),
                "run": run_id,
                "state": np.round(np.asarray(state16, float), 5).tolist(),
                "chunk": np.round(np.asarray(chunk, float), 5).tolist(),
                "bbox_px": [round(float(v), 1) for v in bbox_px],
                "steer": self._steer_kind,
                "contact": self.contact_at is not None,
                "lined_up": self.place_lined,
                "image_age_s": round(t_obs - min(head_cam.t, wrist_cam.t), 4),
                **info,
            },
            jpeg(head_cam),
            jpeg(wrist_cam),
            depth.data if depth is not None else None,
        )

    @staticmethod
    def _chunk_info(chunk: np.ndarray, state16: np.ndarray, latency: float, image_age: float) -> dict:
        joints = np.r_[0:7, 8:15]
        gap = np.abs(chunk[0, joints] - state16[joints])
        travel = np.abs(chunk[-1, joints] - chunk[0, joints])
        return {
            "latency_ms": round(latency * 1000, 1),
            "image_age_ms": round(image_age * 1000, 1),
            # The first target against where the arms are, and how far the chunk goes, rad.
            "gap_rad": round(float(gap.max()), 3),
            "gap_joint": _joint_name(int(joints[int(gap.argmax())])),
            "travel_rad": round(float(travel.max()), 3),
            "travel_joint": _joint_name(int(joints[int(travel.argmax())])),
        }

    def _preview(self) -> None:
        snap = self._snapshot_images()
        if snap is None:
            return
        head_cam, wrist_cam, bbox = snap
        try:
            head = decode_image(head_cam.data, head_cam.encoding, head_cam.width, head_cam.height)
            wrist = decode_image(wrist_cam.data, wrist_cam.encoding, wrist_cam.width, wrist_cam.height)
        except Exception:  # noqa: BLE001 - only a preview
            return
        bbox_px = self._bbox_px(bbox) if bbox else np.full(4, np.nan, np.float32)
        self._store_view(head, wrist, bbox_px)

    def _snapshot_images(self):
        with self.lock:
            head = self.cams.get("head_left")
            wrist = self.cams.get("wrist_right")
            bbox = list(self.bbox) if self.bbox else None
        if head is None or wrist is None:
            return None
        return head, wrist, bbox

    def _store_view(self, head: np.ndarray, wrist: np.ndarray, bbox_px: np.ndarray) -> None:
        if self.policy is None:
            return
        view = self.policy.model_view(head, wrist, bbox_px)
        view = cv2.resize(view, (view.shape[1] * 2, view.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            with self.shared.lock:
                self.shared.view_jpeg = jpeg.tobytes()

    # -- the dora loop ------------------------------------------------------

    def on_event(self, event: dict[str, Any]) -> bool:
        """Handle one dora event. False once the node should stop."""
        kind = event.get("type")
        if kind == "STOP":
            return False
        if kind == "INPUT_CLOSED":
            return event.get("id") != "command"
        if kind != "INPUT":
            return True
        now = time.monotonic()
        input_id = event["id"]
        value = event["value"]
        metadata = event.get("metadata") or {}
        if input_id == "tick":
            self._tick(now)
        elif input_id in ("ik_right", "ik_left"):
            side = input_id.removeprefix("ik_")
            self.ctl.on_ik(side, values(value, "qpos"))
            if self.ctl.mode == PASSTHROUGH:
                self.send(f"position_{side}", value, metadata)
        elif input_id in ("cmd_right", "cmd_left"):
            self.ctl.on_cmd(input_id.removeprefix("cmd_"), values(value, "qpos"))
        elif input_id in ("state_right", "state_left"):
            self._on_state(input_id.removeprefix("state_"), value, metadata, now)
        elif input_id in CAMERAS:
            self._on_camera(CAMERAS[input_id], value, metadata, now)
        elif input_id == DEPTH_INPUT:
            self._on_camera("head_depth", value, metadata, now)
        elif input_id == "gate_state":
            self.gate_state = _json(value) or self.gate_state
        elif input_id == "clutch_state":
            before = self.clutch_state.get("left")
            self.clutch_state = _json(value) or self.clutch_state
            if before in INTRO_STATES and self.clutch_state.get("left") not in INTRO_STATES:
                self._snapshot_due = (now + SNAPSHOT_SETTLE_S, "初期動作後")
        elif input_id == "command":
            return self._on_command(str(value[0].as_py()).strip(), now)
        return True

    def _on_state(self, side: str, value: pa.Array, metadata: dict, now: float) -> None:
        q = values(value, "qpos")
        if q.shape[0] < 8:
            return
        with self.lock:
            self.state[side] = (q[:8].copy(), now)
            other = self.state.get("left" if side == "right" else "right")
        policy = self.policy
        if other is not None and getattr(policy, "uses_history", False):
            # pi0.5's proprio memory: every measured state, right 8 then left 8, when it arrived.
            right, left = (q[:8], other[0]) if side == "right" else (other[0], q[:8])
            policy.observe_state(now, np.concatenate([right, left]))
        names = value.type.names if pa.types.is_struct(value.type) else []
        if "qvel" in names and "qtorque" in names:
            self.state_extra[side] = (values(value, "qvel")[:8].copy(), values(value, "qtorque")[:8].copy())
        self._watch_press(now)
        faults = motor_faults(value)
        if faults != self.motor_faults.get(side, []):
            if faults:
                hint = (
                    " (the motor restarted: no torque until the arm is stopped and started)"
                    if any(f.endswith("=DISABLED") for f in faults)
                    else ""
                )
                self.log(f"{side} arm motors: {', '.join(faults)}{hint}")
            else:
                self.log(f"{side} arm motors: all answering again")
            self.motor_faults[side] = faults
        epoch = start_epoch(metadata)
        if epoch is not None:
            previous = self.epochs.get(side)
            self.epochs[side] = epoch
            if previous is not None and epoch != previous and self.ctl.mode != PASSTHROUGH:
                self.ctl.to_passthrough()
                self.log(f"the {side} arm restarted (start_epoch {epoch}): policy off, back to the clutch")

    def _on_camera(self, name: str, value: pa.Array, metadata: dict, now: float) -> None:
        data = value.to_numpy(zero_copy_only=False).tobytes()
        encoding = str(metadata.get("encoding", "jpeg"))
        cam = _Camera(data, encoding, metadata.get("width"), metadata.get("height"), now)
        with self.lock:
            self.cams[name] = cam
            if name == "head_depth":
                self.depth_meta = dict(metadata)
        if name == "head_depth":
            return
        if name == "head_left":
            if encoding.lower() in ("jpeg", "jpg"):
                self.shared.put_head(data)
            else:
                try:
                    rgb = decode_image(data, encoding, cam.width, cam.height)
                    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    if ok:
                        self.shared.put_head(jpeg.tobytes())
                except Exception:  # noqa: BLE001, S110 - only the UI view
                    pass

    def _on_command(self, command: str, now: float) -> bool:
        if command == "quit":
            self._clutch("quit")
            return False
        if command in EPISODE_END_COMMANDS and self.ctl.mode != PASSTHROUGH:
            why = self.ctl.go_back(now, then=command)
            self.log(
                f"ui {command}: easing back to the clutch first" if why is None else f"ui {command}: {why}"
            )
            if why is not None:
                self._clutch(command)
            return True
        self._clutch(command)
        return True

    def _clutch(self, command: str) -> None:
        self.send("clutch_control", pa.array([command]), {})

    def _tick(self, now: float) -> None:
        self._take_requests(now)
        if self._snapshot_due is not None and now >= self._snapshot_due[0]:
            self._take_snapshot(self._snapshot_due[1])
        self._take_results(now)
        if self.ctl.mode == RUNNING:
            why = self._why_stop(now)
            if why:
                self.ctl.stop(now, why)
                self.log(f"stopped: {why}")
            else:
                self._auto_end(now)
        elif self.ctl.mode == RETREATING:
            why = self._why_stop_arms(now)
            if why:
                self.ctl.stop(now, why)
                self._start_after_retreat = False
                self.log(f"stopped while retreating: {why}")
        before = self.ctl.mode
        out = self.ctl.step(now)
        if self.ctl.mode == STOPPED and self.ctl.reason == RETREATED and before == RETREATING:
            self.log("retreat done")
            if self._start_after_retreat:
                self._start_after_retreat = False
                self._start_policy(now)
                if self.ctl.mode == RUNNING:
                    out = self.ctl.step(now)
        if out is not None:
            metadata = {"timestamp": time.time_ns()}
            for side in SIDES:
                self.send(f"position_{side}", qpos_array(out[side]), metadata)
        if self.ctl.mode == RUNNING and out is not None:
            for side in SIDES:
                self.stall.on_target(side, now, out[side])
            with self.lock:
                measured = [self.state.get(side) for side in SIDES]
            if all(m is not None for m in measured):
                torque = [self.state_extra.get(side, (None, None))[1] for side in SIDES]
                self.runlog.joints(
                    now,
                    np.concatenate([m[0][:8] for m in measured]),
                    None if any(t is None for t in torque) else np.concatenate(torque),
                    np.concatenate([np.asarray(out[side])[:8] for side in SIDES]),
                )
            if now - self._diag_t >= 1.0:
                self._diag_t = now
                self._sample_stall(now)
        if before != self.ctl.mode or self._mode_seen != self.ctl.mode:
            self._mode_changed()
        if now - self._last_status >= 0.1:
            self._last_status = now
            self._publish_status(now)

    def _sample_stall(self, now: float) -> None:
        if self.ctl.chunk_age_s(now) is None:
            return  # holding for the first chunk, not a stall
        parts = []
        for side in SIDES:
            with self.lock:
                measured = self.state.get(side, (None, 0.0))[0]
            velocity, torque = self.state_extra.get(side, (None, None))
            sample = self.stall.sample(side, now, self.ctl.cmd.get(side), measured, velocity, torque)
            if sample is None:
                continue
            self.diag[side] = sample.as_dict()
            parts.append(f"{side[0].upper()}: {sample.text()}")
        if parts:
            # The terminal/log only, not the UI's log list (once a second would flood it).
            self._print("[dora-openarm-policy] stall check  " + "  |  ".join(parts))

    # -- lifting the left arm off the patch (lift.py) ---------------------------

    def _watch_press(self, now: float) -> None:
        """At up to 50 Hz while running: wrist positions, the press detector, and the
        end of a lift (whose result is logged)."""
        if self.fk is None or now - self._wrists_t < 0.02:
            return
        with self.lock:
            right, left = self.state.get("right"), self.state.get("left")
        if right is None or left is None:
            return
        self._wrists_t = now
        self.wrists = self.fk.wrists(np.concatenate([right[0][:8], left[0][:8]]))
        plan = self.lift_plan
        if plan is not None and now > plan.t0 + plan.params.duration_s + 0.3:
            rise = float(self.wrists["left"][2] - plan.start[2])
            drift = float(np.hypot(*(self.wrists["left"][:2] - plan.start[:2])))
            self.lift_last = {"rise_cm": round(rise * 100, 1), "drift_cm": round(drift * 100, 1)}
            self.log(
                f"left-arm lift done: the wrist rose {rise * 100:+.1f} cm "
                f"(target {plan.params.height_m * 100:.0f}), {drift * 100:.1f} cm sideways"
            )
            self.lift_plan = None
        if self.ctl.mode != RUNNING:
            return
        self._watch_place(now)
        if self.ctl.mode != RUNNING:
            return  # the placement started a retreat
        pressed = self.press.update(now, self.wrists["right"], self.wrists["left"])
        if pressed and not self._episode_pressed:
            self._episode_pressed = True
            self.log("the right hand holds the patch: no more retreat or bbox change this episode")
        if (
            pressed
            and self.lift_auto
            and self.lift_plan is None
            and self.lift_run != self.ctl.run_id
            and self.ctl.chunk_age_s(now) is not None
            and now - self._run_started > 2.0
        ):
            d = self.press.last
            self._start_lift(
                now,
                f"the right hand holds the patch ({-d['dz'] * 100:.0f} cm below, {d['dxy'] * 100:.0f} cm apart, both still)",
            )

    def _start_lift(self, now: float, why: str) -> None:
        if self.fk is None or not getattr(self.policy, "supports_steering", self.args.policy == "small_flow"):
            self.log(
                "left-arm lift: needs the small flow or pi0.5 policy (MolmoAct2's sampler cannot be steered here)"
            )
            return
        if self.ctl.mode != RUNNING or self.wrists is None:
            self.log("left-arm lift: only while the policy runs")
            return
        p = self.lift_params
        self.lift_plan = LiftPlan(now, self.wrists["left"].copy(), p)
        self._lift_t0 = now
        self._episode_pressed = True
        self.press_ctl.release()
        if self.contact_at is None and self.fk is not None:
            # The right hand already holds the patch, so it is on the back even though the
            # fingertips never read as past the depth plane (the back curves away from the
            # plane fitted at the bbox top). Without this the placement guidance kept pulling
            # the lifted left arm back to the back against the policy: both arms shook.
            with self.lock:
                right, left = self.state.get("right"), self.state.get("left")
            if right is not None and left is not None:
                q16 = np.concatenate([right[0][:8], left[0][:8]])
                self.contact_at = now
                self.patch_anchor = self.fk.point(q16, "left", FINGERTIP_LOCAL)
                self.log("left fingertips on the back: taken from the press (not seen past the depth plane)")
        self.lift_run = self.ctl.run_id
        self._replan_now.set()
        self.log(f"left-arm lift: {why}; steering it up {p.height_m * 100:.0f} cm over {p.duration_s:g} s")

    def _lift_steering(self, t_obs: float) -> dict:
        """predict() arguments that steer this chunk, if its steps fall in a lift."""
        plan = self.lift_plan
        if plan is None or self.fk is None:
            return {}
        step_s = 1.0 / (30.0 * max(self.ctl.speed, 0.05))
        weights, targets = plan.step_targets(t_obs, 30, step_s)
        if weights.sum() == 0:
            return {}
        p = plan.params
        return {
            "reward": lift_reward(self.fk, weights, targets, p.xy_weight),
            "guidance": p.guidance,
            "refine": p.refine,
        }

    def _start_run_log(self) -> None:
        with self.lock:
            bbox = list(self.bbox) if self.bbox else None
        path = self.runlog.start(
            self.ctl.run_id,
            {
                "policy": self.policy_info,
                "bbox": bbox,
                "bbox_px": None if bbox is None else [round(float(v), 1) for v in self._bbox_px(bbox)],
                "settings": {
                    k: getattr(self.args, k, None)
                    for k in ("policy", "execute_steps", "speed", "seed", "flow_steps", "lift_auto", "place_guide",
                              "place_guidance", "place_top_frac", "right_start", "right_start_guidance", "head_camera",
                              "stroke_guide", "stroke_guidance", "place_press", "press_gap", "recover", "recover_max", "retreat_m")
                },
            },
        )
        if path is not None:
            self.log(f"recording this run to {path}")

    # -- placing the patch at the bbox, then starting the right arm (place.py) ----

    def _make_place_target(self) -> None:
        """The fingertip target from the latest head depth and bbox (once per run or bbox)."""
        with self.lock:
            depth = self.cams.get("head_depth")
            meta = dict(self.depth_meta)
            bbox = list(self.bbox) if self.bbox else None
        if self._episode_depth is not None:
            # The back as seen at the episode's Start: later (a retry, a new bbox) the
            # arms are in front of it and their depth would bend the plane fitted in the bbox.
            depth, meta = self._episode_depth
        if self.head_cam is None or bbox is None:
            return
        if depth is None:
            error = "no head depth (camera_head_depth)"
            if error != self.place_error:
                self.log(f"placement: {error}")
            self.place_error = error
            return
        try:
            d = cv2.imdecode(np.frombuffer(depth.data, np.uint8), cv2.IMREAD_UNCHANGED)
            if d is None or d.dtype != np.uint16:
                raise ValueError(f"not a 16-bit depth image ({depth.encoding})")
            cam = self.head_cam.with_intrinsics(meta)
            target = make_target(d, self._bbox_px(bbox), cam, self.place_params)
            error = None if target is not None else "no depth on the back inside the bbox"
        except Exception as e:  # noqa: BLE001 - reported; the policy runs unguided
            target, error = None, f"{type(e).__name__}: {e}"
        if target is None:
            if error != self.place_error:
                self.log(f"placement: {error}")
            self.place_error = error
            return
        self.place_target, self.place_error = target, None
        x, y, z = (target.point * 100).round(1)
        self.log(f"placement: fingertip target ({x}, {y}, {z}) cm in arm_origin, {target.cam_point[2] * 100:.0f} cm from the camera")

    def _watch_place(self, now: float) -> None:
        """While running (up to 50 Hz): the target, the contact, the right arm's start."""
        if self.fk is None or self.wrists is None or not (self.args.place_guide or self.args.right_start):
            return
        bbox_px = tuple(float(v) for v in self._bbox_px(self.bbox)) if self.bbox else None
        stale = self.place_target is None or (bbox_px is not None and self.place_target.bbox_px != bbox_px)
        if stale and now - self._place_tried >= 1.0:
            self._place_tried = now
            self._make_place_target()
        target = self.place_target
        if target is None:
            return
        with self.lock:
            right, left = self.state.get("right"), self.state.get("left")
        q16 = np.concatenate([right[0][:8], left[0][:8]])
        tip = self.fk.point(q16, "left", FINGERTIP_LOCAL)
        touched = self.contact.update(now, tip, self.wrists["left"], target)
        if self.args.place_press:
            command = self.ctl.command16()
            tip_cmd = None if command is None else self.fk.point(command, "left", FINGERTIP_LOCAL)
            allow = self.args.place_guide and self.contact_at is None and self._lift_t0 is None
            was = self.press_ctl.engaged
            blocked = self.press_ctl.update(now, target, tip, tip_cmd, self.wrists["left"], allow)
            if self.press_ctl.engaged and not was:
                a, o = target.distances(tip)
                self.log(f"left press: pressing the fingertips into the back ({a * 100:.1f} cm from the target, {o * 100:+.1f} cm off it)")
            # Blocked by the back: the command is well past the fingertips and they are still.
            touched = touched or blocked
        along, _ = target.distances(tip)
        if not self.place_lined and along <= self.place_params.align_m:
            self.place_lined = True
            self.log(f"placement: lined up {along * 100:.1f} cm from the target; pressing it")
        self._touch_since = (self._touch_since or now) if touched else None
        if self.args.place_guide and not self.place_lined:
            # Touching before lining up: wait for the line-up, but not for good.
            touched = touched and now - self._touch_since >= self.place_params.unaligned_contact_s
        if self.contact_at is None and touched and now - self._run_started > 1.0:
            self.contact_at = now
            self.patch_anchor = tip.copy()
            c = self.contact.last
            ps = self.press_ctl.status()
            self.log(
                f"left fingertips on the back: {c['along_cm']} cm from the target along it, {c['out_cm']:+} cm off it"
                + (f"; pressed {ps['depth_cm']} cm in, command {ps['gap_cm']} cm past them (~{ps['force_n']} N)" if ps["engaged"] else "")
            )
            if self.args.right_start and self.right_run != self.ctl.run_id:
                self.right_plan = RightStartPlan(
                    now, self.wrists["right"].copy(), self.wrists["left"] + PRESS_OFFSET, self.right_params
                )
                self.right_run = self.ctl.run_id
                self._replan_now.set()
                dist = np.linalg.norm(self.right_plan.goal - self.right_plan.start)
                self.log(f"right arm start: steering it {dist * 100:.0f} cm to the press point over {self.right_params.duration_s:g} s")
        plan = self.right_plan
        if plan is not None:
            left_cm = float(np.linalg.norm(self.wrists["right"] - plan.goal))
            if left_cm <= plan.params.done_m or now > plan.t0 + plan.params.duration_s + 1.0:
                moved = float(np.linalg.norm(self.wrists["right"] - plan.start))
                self.right_last = {"moved_cm": round(moved * 100, 1), "to_go_cm": round(left_cm * 100, 1)}
                self.log(f"right arm start done: moved {moved * 100:.1f} cm, {left_cm * 100:.1f} cm from the press point")
                self.right_plan = None
        if self.args.recover and not self._episode_pressed and self._lift_t0 is None:
            why = self.failure.update(
                now, now - self._run_started, tip, self.wrists["left"], target,
                contact=self.contact_at is not None, pressing=self.press_ctl.engaged,
            )
            if why is not None:
                self._recover(now, why)

    def _auto_end(self, now: float) -> None:
        """Back to where Start was pressed once the patch has had its time (AUTO_END).

        In the demonstrations the episode ended within 15.8 s of the left lift (90 %,
        median 11.1) and within 25.8 s of the press (90 %): the policy instead kept
        stroking the patch."""
        if not self.args.auto_end or self._auto_ended or self.ctl.mode != RUNNING:
            return
        if self._lift_t0 is not None:
            base, wait, what = self._lift_t0, self.args.auto_end_after_lift, "the left-arm lift"
        elif self.contact_at is not None:
            base, wait, what = self.contact_at, self.args.auto_end_after_contact, "the patch went on"
        else:
            # Neither seen: the demonstrations all ended within 56 s, 90 % within 42 s.
            base, wait, what = self._run_started, self.args.auto_end_max, "Start"
        if now - base < wait:
            return
        self._auto_ended = True
        why = self.ctl.go_back(now, then="success")
        self.log(f"episode end: {wait:g} s after {what}; easing back" + ("" if why is None else f" ({why})"))
        if why is not None:
            self._clutch("success")

    # -- pressing, retreating and retrying (press.py) ---------------------------

    def _adjust(self, q16: np.ndarray, now: float) -> np.ndarray:
        """Every running target: the left arm's press into the back added."""
        if self.fk is None or not self.args.place_press:
            return q16
        return self.press_ctl.apply(self.fk, q16, now)

    def _recover(self, now: float, why: str) -> None:
        """A placement failure before the right hand pressed: retreat and try again, or
        end the episode once the retries are used up."""
        self.recovery_last = {"why": why, "attempt": self._recoveries + 1, "max": self.args.recover_max}
        if self._recoveries >= self.args.recover_max:
            self.log(f"placement failed ({why}); {self.args.recover_max} retries used: ending the episode")
            self._auto_ended = True
            back = self.ctl.go_back(now, then="fail")
            if back is not None:
                self.ctl.stop(now, f"placement failed: {why}")
                self.log(f"stopped: cannot go back ({back})")
            return
        self._recoveries += 1
        self._begin_retreat(now, f"recovery {self._recoveries}/{self.args.recover_max}: {why}", restart=True)

    def _begin_retreat(self, now: float, reason: str, restart: bool) -> bool:
        """Ease the left fingertips off the back along its normal (to retreat_m off it)
        and the right arm back to where the episode started, then (``restart``) run the
        policy again from there, aiming at the bbox as it is then."""
        command = self.ctl.command16()
        if self.fk is None or command is None:
            self.log(f"cannot retreat ({reason}): {'no forward kinematics' if self.fk is None else 'no command yet'}")
            return False
        target = self.place_target
        normal = DEFAULT_BACK_NORMAL if target is None else target.normal
        tip = self.fk.point(command, "left", FINGERTIP_LOCAL)
        out = 0.0 if target is None else target.distances(tip)[1]
        lower, upper = self.left_limits if self.left_limits is not None else (None, None)
        goal, move, err = retreat_target(self.fk, command, normal, out, self.args.retreat_m, lower, upper)
        right_moved = 0.0
        if self._episode_home is not None:
            home = self._episode_home
            right_moved = float(np.linalg.norm(self.fk.wrists(command)["right"] - self.fk.wrists(home)["right"]))
            if right_moved > RIGHT_HOME_M:
                goal[0:7] = home[0:7]
        self.press_ctl.reset()
        why = self.ctl.retreat(now, goal, reason)
        if why is not None:
            self.log(f"cannot retreat ({reason}): {why}")
            return False
        self._start_after_retreat = restart
        self.log(
            f"retreat ({reason}): left fingertips {move * 100:.1f} cm off the back"
            + (f" (IK {err * 100:.1f} cm short)" if err > 0.005 else "")
            + (f", right arm back {right_moved * 100:.0f} cm to the episode's start" if right_moved > RIGHT_HOME_M else "")
            + f", over {self.ctl._ret_s:.1f} s"
            + ("; then the policy again" if restart else "")
        )
        return True

    def _start_policy(self, now: float) -> None:
        """Start (the UI, the voice, a retry): a new episode after the intro, else a new
        run in this one (after retreating first if the bbox changed while stopped)."""
        if self.ctl.mode == RETREATING:
            self._start_after_retreat = True
            self.log("start: once the retreat is over")
            return
        if self.ctl.mode == RUNNING:
            return  # already (e.g. the voice's Start after a bbox that restarted it)
        if self._retreat_on_start is not None and self.ctl.mode == STOPPED and self._episode:
            reason, self._retreat_on_start = self._retreat_on_start, None
            if self._begin_retreat(now, reason, restart=True):
                return
        why = self._why_not_start(now)
        new_episode = self.ctl.mode == PASSTHROUGH
        if why is None:
            why = self.ctl.start(now)
        if why is not None:
            self.log(f"cannot start: {why}")
            return
        self._run_started = now
        if new_episode:
            self._episode = True
            self._episode_pressed = False
            self._episode_home = self.ctl.command16()
            with self.lock:
                depth = self.cams.get("head_depth")
                meta = dict(self.depth_meta)
            self._episode_depth = None if depth is None else (depth, meta)
            self._recoveries = 0
            self._retreat_on_start = None
            self.recovery_last = None
        self.log(f"policy started (run {self.ctl.run_id})")

    def _on_bbox_during_episode(self, now: float, bbox) -> bool:
        """A bbox from the UI or the voice while an episode is on. False: refused."""
        if self._episode_pressed:
            self.log("bbox change refused: the right hand has held the patch (only before that)")
            return False
        with self.lock:
            self.bbox = bbox
        reason = "intervention: the bbox changed"
        if self.ctl.mode == RUNNING or (self.ctl.mode == STOPPED and self.ctl.reason == "voice"):
            # Stopped by a voice (the browser stops the robot at its first sound): the new
            # bbox is the answer, so it goes on at once, from off the back.
            self._begin_retreat(now, reason, restart=True)
        elif self.ctl.mode == STOPPED:
            self._retreat_on_start = reason
            self.log("bbox changed while stopped: the left hand retreats from the back on Start, then aims there")
        return True

    def _stroke_active(self) -> bool:
        """After this run's left-arm lift is over: the right hand strokes the patch."""
        return (
            self.args.stroke_guide
            and self.patch_anchor is not None
            and self.place_target is not None
            and self._lift_t0 is not None
            and self.lift_plan is None
        )

    def _steering(self, t_obs: float) -> dict:
        """predict() arguments for this chunk: the lift, else the right arm's start, else the placement."""
        steer = self._lift_steering(t_obs)
        self._steer_kind = "lift" if steer else None
        if steer or self.fk is None:
            return steer
        step_s = 1.0 / (30.0 * max(self.ctl.speed, 0.05))
        # Every steered chunk also stays on the previous one where they overlap in time.
        previous = aligned_previous(self._prev_chunk, self._prev_t, t_obs, 30, step_s)
        keep = consistency_reward(previous) if previous is not None else None
        plan = self.right_plan
        if plan is not None:
            self._steer_kind = "right_start"
            weights, targets = plan.step_targets(t_obs, 30, step_s)
            return {
                "reward": combine(right_start_reward(self.fk, targets, weights), keep),
                "guidance": plan.params.guidance,
                "refine": plan.params.refine,
            }
        if self._stroke_active():
            self._steer_kind = "stroke"
            return {
                "reward": combine(stroke_reward(self.fk, self.patch_anchor, STROKE_WEIGHTS), keep),
                "guidance": self.args.stroke_guidance,
                "refine": 2,
            }
        target = self.place_target
        if self.args.place_guide and target is not None and self.contact_at is None and self._lift_t0 is None:
            # The chunk's second half, ramping up: where the move ends, not how it starts.
            weights = PLACE_WEIGHTS
            self._steer_kind = "place"
            return {
                "reward": combine(
                    place_reward(
                        self.fk,
                        target,
                        weights,
                        press_m=self.place_params.press_m,
                        standoff_m=0.0 if self.place_lined else self.place_params.standoff_m,
                    ),
                    keep,
                ),
                "guidance": self.place_params.guidance,
                "refine": self.place_params.refine,
            }
        return {}

    def _mode_changed(self) -> None:
        previous = self._mode_seen
        if self.ctl.mode == RUNNING and previous != RUNNING:
            self._start_run_log()
        elif previous == RUNNING and self.ctl.mode != RUNNING:
            self.runlog.stop(
                {
                    "end_mode": self.ctl.mode,
                    "reason": self.ctl.reason,
                    "place_target_cm": None if self.place_target is None else [round(float(v) * 100, 2) for v in self.place_target.point],
                    "fingertips": self.contact.last,
                    "contact": self.contact_at is not None,
                    "right_last": self.right_last,
                    "press": self.press_ctl.status(),
                    "failure": self.failure.last,
                    "recovery": self.recovery_last,
                }
            )
        self.log(f"mode: {self.ctl.mode}")
        if (
            self.ctl.mode == RUNNING
            and self._mode_seen == PASSTHROUGH
            and getattr(self.policy, "uses_history", False)
        ):
            # A new episode (Start after the intro): the memory starts empty, as at frame 0 of
            # a recorded episode. Stop -> Start within the episode keeps it.
            self.policy.reset_history()
        if self.ctl.mode == RUNNING:
            self.stall.reset()
            self.diag = {}
            self.press.reset()
            # Each run aims again: the target from the depth as the run starts.
            self.place_target = None
            self.place_error = None
            self._place_tried = 0.0
            self.place_lined = False
            self._touch_since = None
            self.patch_anchor = None
            self._lift_t0 = None
            self._auto_ended = False
            self.contact.reset()
            self.contact_at = None
            self.failure.reset()
        else:
            self.lift_plan = None
            self.right_plan = None
        self.press_ctl.reset()
        if self.ctl.mode == PASSTHROUGH:
            # Back with the clutch: the episode is over.
            self._episode = False
            self._episode_pressed = False
            self._episode_depth = None
            self._retreat_on_start = None
            self._start_after_retreat = False
        self._mode_seen = self.ctl.mode
        if self.ctl.mode == STOPPED:
            self._snapshot_due = (time.monotonic() + SNAPSHOT_SETTLE_S, "動作完了後")
        if self.ctl.mode == PASSTHROUGH and self.ctl.after_return:
            then, self.ctl.after_return = self.ctl.after_return, None
            self._clutch(then)
            self.log(f"back with the clutch; sent {then!r} to it")

    def _take_snapshot(self, label: str) -> None:
        self._snapshot_due = None
        with self.shared.lock:
            jpeg = self.shared.head_jpeg
            if jpeg is None:
                return
            self.shared.snapshot_jpeg = jpeg
        seq = (self.snapshot or {}).get("seq", 0) + 1
        self.snapshot = {"seq": seq, "label": label, "time": time.strftime("%H:%M:%S")}
        self.log(f"head_left snapshot for the bbox: {label}")

    def _take_requests(self, now: float) -> None:
        while True:
            try:
                kind, payload = self.shared.requests.get_nowait()
            except queue.Empty:
                return
            if kind == "lift_auto":
                self.lift_auto = bool(payload)
                self.log(f"left-arm lift on press: {'on' if self.lift_auto else 'off'}")
                continue
            if kind == "vad_stats":
                self._on_vad_stats(payload, now)
                continue
            if kind == "speed":
                self.ctl.set_speed(now, payload)
                self.log(f"playback speed {self.ctl.speed * 100:.0f}%")
                continue
            if kind == "bbox":
                if payload is not None and self._episode and self.ctl.mode != PASSTHROUGH:
                    if self._on_bbox_during_episode(now, payload):
                        self.log("bbox set: " + ", ".join(f"{v:.0f}" for v in self._bbox_px(payload)) + " (1280x720 px)")
                    continue
                with self.lock:
                    self.bbox = payload
                self.log(
                    "bbox cleared"
                    if payload is None
                    else "bbox set: "
                    + ", ".join(f"{v:.0f}" for v in self._bbox_px(payload))
                    + " (1280x720 px)"
                )
                if payload is None and self.ctl.mode == RUNNING:
                    self.ctl.stop(now, "bbox cleared")
                    self.log("stopped: bbox cleared")
            elif payload in ("stop", "voice_stop"):
                if self.ctl.mode in (RUNNING, "returning", RETREATING):
                    who = "voice" if payload == "voice_stop" else "UI"
                    self.ctl.stop(now, who)
                    self._start_after_retreat = False
                    self.log(f"stopped by the {who}")
            elif payload == "start":
                self._start_policy(now)
            elif payload == "proceed":
                if self.ctl.mode == PASSTHROUGH:
                    self._clutch("proceed")
                    self.log("sent 'proceed' to the clutch (the gripper closes, then turns back)")
                else:
                    self.log("'proceed' is only for the intro; the policy has the arms")
            elif payload == "reset":
                why = self.ctl.go_back(now, then="cancel")
                if why is not None:
                    self.log(f"cannot go back: {why}")
                elif self.ctl.mode == PASSTHROUGH and self.ctl.after_return:
                    self._mode_changed()
                else:
                    self.log("easing back to the clutch's pose, then the intro again")
            elif payload == "lift":
                self._start_lift(now, "asked from the UI")
            elif payload == "snapshot":
                self._take_snapshot("手動")
            elif payload == "test":
                if self.policy is None:
                    self.log("test: the policy is not loaded")
                elif self.ctl.mode == RUNNING:
                    self.log("test: the policy is running")
                else:
                    self._test.set()

    def _on_vad_stats(self, stats: dict, now: float) -> None:
        """The browser's speech detection, every 2 s: logged every 10 s, and at once
        when it heard a new onset, so misdetection can be read back from the log."""
        onsets = stats.get("onsets")
        new_onset = onsets is not None and onsets != self._vad_onsets
        self._vad_onsets = onsets
        if not new_onset and now - self._vad_logged < 10.0:
            return
        self._vad_logged = now

        def db(key):
            value = stats.get(key)
            return "-" if not isinstance(value, (int, float)) else f"{value:.0f}"

        self._print(
            "[dora-openarm-policy] voice detection: level p50 "
            f"{db('level_p50')} max {db('level_max')} dB, floor {db('floor')} dB, "
            f"sensitivity {db('sensitivity')} dB, min {db('min_level')} dB, "
            f"speaking={stats.get('speaking')} onsets={onsets} sent={stats.get('sent')} "
            f"silent_frames={stats.get('silent_frames')} tts={stats.get('tts')} rate={stats.get('rate')}"
        )

    def _take_results(self, now: float) -> None:
        while True:
            try:
                item = self.results.get_nowait()
            except queue.Empty:
                return
            if item[0] == "chunk":
                _, chunk, t_obs, run_id, info = item
                if self.ctl.on_chunk(chunk, t_obs, run_id, now):
                    self.infer.update(info)
                    self.infer["count"] += 1
                    self._viz_traj = self._chunk_path(chunk)
            elif item[0] == "error":
                self.infer["error"] = item[1]
                if self.ctl.mode == RUNNING and item[2] == self.ctl.run_id:
                    self.ctl.stop(now, f"inference failed: {item[1]}")
                    self.log(f"stopped: inference failed: {item[1]}")
            elif item[0] == "test":
                self.infer["test"] = item[1]
                info = item[1]
                self.log(
                    f"test inference: first target {info['gap_rad']} rad from the arm "
                    f"({info['gap_joint']}), chunk moves up to {info['travel_rad']} rad "
                    f"({info['travel_joint']}), {info['latency_ms']} ms"
                )
            elif item[0] == "test_error":
                self.log(f"test: {item[1]}")

    def _why_stop_arms(self, now: float) -> str | None:
        for side in SIDES:
            if self.motor_faults.get(side):
                return f"{side} arm {', '.join(self.motor_faults[side])}"
        for side in SIDES:
            gate = self.gate_state.get(side) or {}
            if gate.get("state") not in (None, "engaged"):
                return f"gate {side}: {gate.get('state')} ({gate.get('reason')})"
        return None

    def _why_stop(self, now: float) -> str | None:
        why = self._why_stop_arms(now)
        if why:
            return why
        with self.lock:
            cams = dict(self.cams)
            state = dict(self.state)
        for name in CAMERAS.values():
            cam = cams.get(name)
            if cam is None or now - cam.t > self.args.camera_timeout:
                return f"{name} camera stale"
        for side in SIDES:
            if side not in state or now - state[side][1] > self.args.state_timeout:
                return f"{side} arm state stale"
        if self.ctl.chunk_age_s(now) is None and now - self._run_started > 3.0:
            return "no chunk from the policy within 3 s"
        age = self.ctl.chunk_age_s(now)
        if age is not None and age > 1.5:
            return f"the last chunk is {age:.1f} s old"
        return None

    def _why_not_start(self, now: float) -> str | None:
        if self.policy is None:
            return self.policy_error or "the policy is still loading"
        if self.bbox is None:
            return "drag a bbox on head_left first"
        if self.ctl.mode == "returning":
            return "the arms are going back"
        if self.ctl.mode == RETREATING:
            return None  # Start then runs once the retreat is over
        for side in SIDES:
            if self.motor_faults.get(side):
                return f"{side} arm {', '.join(self.motor_faults[side])} (stop and start the arm)"
        for side in SIDES:
            gate = self.gate_state.get(side) or {}
            if gate.get("state") != "engaged":
                return f"gate {side} is {gate.get('state')} ({gate.get('reason')})"
            if self.clutch_state.get(side) in INTRO_STATES:
                return f"the {side} arm's intro is not done ({self.clutch_state.get(side)})"
        with self.lock:
            cams = dict(self.cams)
            state = dict(self.state)
        for name in CAMERAS.values():
            if name not in cams or now - cams[name].t > self.args.camera_timeout:
                return f"no fresh {name} image"
        for side in SIDES:
            if side not in state or now - state[side][1] > self.args.state_timeout:
                return f"no fresh {side} arm state"
        return None

    # -- what the UI draws on head_left ------------------------------------------

    def _pixel(self, p_arm) -> list[float] | None:
        """Normalized head_left coordinates (0..1) of a point in arm_origin."""
        if self.head_cam is None:
            return None
        uv = self.head_cam.to_pixel(p_arm)
        if uv is None:
            return None
        return [round(uv[0] / BBOX_REF[0], 4), round(uv[1] / BBOX_REF[1], 4)]

    def _chunk_path(self, chunk: np.ndarray) -> dict | None:
        """Both fingertips over the chunk (every 3rd step: 0.1 s), on head_left."""
        if self.fk is None or self.head_cam is None:
            return None
        out = {}
        for side in SIDES:
            pts = [self._pixel(self.fk.point(np.asarray(chunk[k], float), side, FINGERTIP_LOCAL))
                   for k in range(0, len(chunk), 3)]
            out[side] = [p for p in pts if p is not None]
        return out

    def _viz(self, now: float) -> dict:
        ps = self.press_ctl.status()
        if now - (self._force_hist[-1][0] + self._force_t0 if self._force_hist else -1.0) >= 0.1:
            self._force_hist.append((round(now - self._force_t0, 2), ps["force_n"] if ps["engaged"] else 0.0,
                                     ps["depth_cm"], int(ps["blocked"])))
        tips = {}
        if self.fk is not None:
            with self.lock:
                right, left = self.state.get("right"), self.state.get("left")
            if right is not None and left is not None:
                q16 = np.concatenate([right[0][:8], left[0][:8]])
                tips = {side: self._pixel(self.fk.point(q16, side, FINGERTIP_LOCAL)) for side in SIDES}
        target = self.place_target
        return {
            "tips": tips,
            "traj": self._viz_traj if self.ctl.mode == RUNNING else None,
            "target": None if target is None else self._pixel(target.point),
            "steer": self._steer_kind if self.ctl.mode == RUNNING else None,
            "force": list(self._force_hist),
            "force_t": round(now - self._force_t0, 2),
            "press": ps,
        }

    def _publish_status(self, now: float) -> None:
        with self.lock:
            cams = {n: round(now - c.t, 3) for n, c in self.cams.items()}
            size = None
            if "head_left" in self.cams:
                c = self.cams["head_left"]
                size = [c.width, c.height]
            bbox = list(self.bbox) if self.bbox else None
        status = {
            "mode": self.ctl.mode,
            "reason": self.ctl.reason,
            "run": self.ctl.run_id,
            "bbox": bbox,
            "bbox_px": None if bbox is None else [round(float(v)) for v in self._bbox_px(bbox)],
            "head_size": size,
            "camera_age_s": cams,
            "gate": self.gate_state,
            "motor_faults": self.motor_faults,
            "clutch": self.clutch_state,
            "policy": {"loaded": self.policy is not None, "error": self.policy_error, **self.policy_info},
            "inference": dict(self.infer),
            "execute_steps": self.args.execute_steps,
            "speed": self.ctl.speed,
            "diag": self.diag if self.ctl.mode == RUNNING else {},
            "lift": {
                "available": self.fk is not None and self.args.policy == "small_flow",
                "auto": self.lift_auto,
                "active": self.lift_plan is not None,
                "done_this_run": self.lift_run == self.ctl.run_id,
                "last": self.lift_last,
                "press": {
                    k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.press.last.items()
                },
                "height_cm": round(self.lift_params.height_m * 100),
                "duration_s": self.lift_params.duration_s,
            },
            "place": {
                "guide": bool(self.args.place_guide),
                "right_start": bool(self.args.right_start),
                "camera": self.head_cam is not None,
                "error": self.place_error,
                "target_cm": None if self.place_target is None else [round(float(v) * 100, 1) for v in self.place_target.point],
                "fingertips": self.contact.last,
                "lined_up": self.place_lined,
                "contact": self.contact_at is not None,
                "right_active": self.right_plan is not None,
                "right_last": self.right_last,
                "press": self.press_ctl.status(),
            },
            "recovery": {
                "on": bool(self.args.recover),
                "episode": self._episode,
                # Interventions (a new bbox) are taken until the right hand holds the patch.
                "intervention_open": not self._episode_pressed,
                "retries": self._recoveries,
                "max": self.args.recover_max,
                "last": self.recovery_last,
                "failure": self.failure.last,
            },
            "chunk_left_s": round(self.ctl.chunk_left_s(now), 2),
            "viz": self._viz(now),
            "can_start": self._why_not_start(now),
            "snapshot": self.snapshot,
            "log": list(self._log_lines),
        }
        with self.shared.lock:
            status["assistant"] = dict(self.shared.assistant_status)
            status["presets"] = self.presets_status
            self.shared.status = status


_JOINTS = (
    [f"right_j{i}" for i in range(1, 8)]
    + ["right_gripper"]
    + [f"left_j{i}" for i in range(1, 8)]
    + ["left_gripper"]
)


def _joint_name(index: int) -> str:
    return _JOINTS[index]


def _json(value: pa.Array) -> dict | None:
    try:
        obj = json.loads(str(value[0].as_py()))
    except (IndexError, TypeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def build_parser() -> argparse.ArgumentParser:
    env = os.environ.get
    p = argparse.ArgumentParser(prog="dora-openarm-policy", description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--policy",
        choices=["small_flow", "molmoact2", "pi05"],
        default=env("POLICY") or "small_flow",
        help="small_flow (training/small_flow), molmoact2 (training/molmoact2, a merged checkpoint) "
        "or pi05 (training/pi05, a stepN/ folder)",
    )
    p.add_argument(
        "--pi05-checkpoint",
        default=env("PI05_CHECKPOINT") or "training/pi05/runs/pi05_bbox_mem/step20000",
        help="a training/pi05 checkpoint folder (model.safetensors, config.json, policy_config.json, tokenizer/)",
    )
    p.add_argument(
        "--pi05-dir",
        default=env("PI05_DIR") or "training/pi05",
        help="the pi0.5 training code whose model, preprocessing and proprio memory are used",
    )
    p.add_argument(
        "--pi05-precision",
        choices=["bf16", "fp32"],
        default=env("PI05_PRECISION") or "bf16",
        help="bf16: ~9 GB of VRAM; fp32: ~20 GB, numerically the training-time evaluation",
    )
    p.add_argument(
        "--history-rate",
        type=float,
        default=float(env("PI05_HISTORY_HZ") or 10.0),
        help="pi0.5 proprio memory: interval of its 10 past states, 5..15 Hz (trained range)",
    )
    p.add_argument(
        "--molmoact2-checkpoint",
        default=env("MOLMOACT2_CHECKPOINT")
        or "training/molmoact2/checkpoints/molmoact2-think-openarm-bbox-lora-h200/step2000-merged",
    )
    p.add_argument(
        "--molmoact2-experiments",
        default=env("MOLMOACT2_EXPERIMENTS") or "lib/molmoact2/experiments",
        help="the MolmoAct2 release code (git submodule lib/molmoact2)",
    )
    p.add_argument(
        "--checkpoint", default=env("POLICY_CHECKPOINT", "training/small_flow/runs/flow40k_v3/step20000.pt")
    )
    p.add_argument(
        "--small-flow",
        default=env("SMALL_FLOW_PY", "training/small_flow/small_flow.py"),
        help="the training script whose model and preprocessing are used",
    )
    p.add_argument(
        "--execute-steps",
        type=int,
        default=int(env("EXECUTE_STEPS") or 0) or None,
        help="chunk steps (30 fps) executed before the next inference's chunk takes over "
        "(default 10); keep it plus the inference time under the chunk's 30 steps",
    )
    p.add_argument(
        "--flow-steps", type=int, default=int(env("FLOW_STEPS", "10")), help="Euler steps per sample"
    )
    p.add_argument(
        "--return-speed",
        type=float,
        default=float(env("RETURN_SPEED", "0.3")),
        help="rad/s for the joint that moves most when easing back to the clutch",
    )
    p.add_argument(
        "--blend-s",
        type=float,
        default=float(env("BLEND_S") or 0) or None,
        help="seconds over which a new chunk is cross-faded in (default 0.15, MolmoAct2 0.4); "
        "longer if the gate holds with 'jump' because consecutive chunks disagree",
    )
    p.add_argument(
        "--speed",
        type=float,
        default=float(env("POLICY_SPEED") or 0) or None,
        help="playback speed of the chunks, 0.05..1 (default 1, MolmoAct2 0.5); the UI's slider "
        "changes it while running",
    )
    p.add_argument(
        "--lift-auto",
        default=(env("LIFT_AUTO") or "on").strip().lower() not in ("off", "0", "false", "no"),
        type=lambda s: str(s).strip().lower() not in ("off", "0", "false", "no"),
        help="lift the left arm off the patch once the right hand holds it (on/off)",
    )
    p.add_argument("--lift-height", type=float, default=float(env("LIFT_HEIGHT") or 0.10), help="metres")
    p.add_argument("--lift-duration", type=float, default=float(env("LIFT_DURATION") or 1.0), help="seconds")
    p.add_argument(
        "--lift-guidance",
        type=float,
        default=float(env("LIFT_GUIDANCE") or 0.1),
        help="VLS guidance strength (0.1 lifts ~9 of 10 cm in the recorded tests)",
    )
    on = lambda s: str(s).strip().lower() not in ("", "off", "0", "false", "no")  # noqa: E731
    p.add_argument(
        "--place-guide",
        type=on,
        default=on(env("PLACE_GUIDE") or "on"),
        help="steer the left fingertips to the bbox's top projected onto the back (on/off, place.py)",
    )
    p.add_argument("--place-guidance", type=float, default=float(env("PLACE_GUIDANCE") or 0.8))
    p.add_argument(
        "--place-top-frac",
        type=float,
        default=float(env("PLACE_TOP_FRAC") or 0.1),
        help="how far below the bbox's top edge to aim, as a fraction of its height",
    )
    p.add_argument(
        "--right-start",
        type=on,
        default=on(env("RIGHT_START") or "off"),
        help="once the left fingertips are on the back, steer the right arm to the press point (on/off)",
    )
    p.add_argument("--right-start-guidance", type=float, default=float(env("RIGHT_START_GUIDANCE") or 2.0))
    p.add_argument(
        "--stroke-guide",
        type=on,
        default=on(env("STROKE_GUIDE") or "on"),
        help="after the left-arm lift, keep the right fingertips' strokes on the patch (on/off, place.py)",
    )
    p.add_argument("--stroke-guidance", type=float, default=float(env("STROKE_GUIDANCE") or 0.8))
    p.add_argument(
        "--place-press",
        type=on,
        default=on(env("PLACE_PRESS") or "on"),
        help="press the left fingertips into the back once they are in front of the target (on/off, press.py)",
    )
    p.add_argument("--press-gap", type=float, default=float(env("PRESS_GAP_M") or 0.015),
                   help="m the command is kept past the blocked fingertips (~340 N/m: 0.015 is ~5 N)")
    p.add_argument(
        "--recover",
        type=on,
        default=on(env("RECOVER") or "on"),
        help="before the right hand presses, retreat and retry when the placement fails (on/off)",
    )
    p.add_argument("--recover-max", type=int, default=int(env("RECOVER_MAX") or 2),
                   help="retries per episode; then the arms go back and the episode ends as a failure")
    p.add_argument("--retreat-m", type=float, default=float(env("RETREAT_M") or 0.08),
                   help="how far off the back the left fingertips retreat (m)")
    p.add_argument("--joint-limits", default=env("JOINT_LIMITS")
                   or "nodes/dora-openarm-teleop/src/dora_openarm_teleop/joint_limits.yaml")
    p.add_argument(
        "--auto-end",
        type=on,
        default=on(env("AUTO_END") or "on"),
        help="ease back and end the episode a while after the patch is on (on/off)",
    )
    p.add_argument("--auto-end-after-lift", type=float, default=float(env("AUTO_END_AFTER_LIFT_S") or 16.0))
    p.add_argument("--auto-end-after-contact", type=float, default=float(env("AUTO_END_AFTER_CONTACT_S") or 26.0))
    p.add_argument("--auto-end-max", type=float, default=float(env("AUTO_END_MAX_S") or 45.0))
    p.add_argument(
        "--run-log",
        type=on,
        default=on(env("POLICY_RUN_LOG") or "on"),
        help="record every run (images, depth, chunks, joints) under --run-log-dir (on/off, runlog.py)",
    )
    p.add_argument("--run-log-dir", default=env("POLICY_RUN_LOG_DIR") or "out/policy-runs")
    p.add_argument(
        "--head-camera",
        default=env("HEAD_CAMERA") or "configs/head_camera.json",
        help="the head camera's pose in arm_origin (scripts/calibrate-head-camera.py)",
    )
    p.add_argument(
        "--seed",
        default=env("POLICY_SEED") or "0",
        help="the flow's starting noise for every inference, so that consecutive chunks of the "
        "same scene agree; 'random' draws fresh noise each time",
    )
    p.add_argument("--camera-timeout", type=float, default=0.5)
    p.add_argument("--state-timeout", type=float, default=0.25)
    p.add_argument("--host", default=env("POLICY_UI_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(env("POLICY_UI_PORT", "8010")))
    # The voice assistant (assistant.py): speech recognition and speech on this PC,
    # the decisions on the user's ChatGPT plan (Sign in with ChatGPT: scripts/chatgpt-login).
    p.add_argument("--presets", default=env("PATCH_PRESETS", "configs/patch_presets.yaml"))
    p.add_argument("--vlm-model", default=env("VLM_MODEL", "gpt-6.2-sol"))
    p.add_argument("--stt-model", default=env("STT_MODEL", "reazonspeech-k2-v2"),
                   help="reazonspeech-k2-v2 (CPU), or a Whisper model on the Hugging Face hub (GPU)")
    p.add_argument("--voice-log-dir", default=env("VOICE_LOG_DIR", "out/voice-log"),
                   help="every utterance (WAV) and what speech recognition heard; empty: off")
    p.add_argument("--voicevox-url", default=env("VOICEVOX_URL", "http://127.0.0.1:50021"))
    p.add_argument("--voicevox-speaker", type=int, default=int(env("VOICEVOX_SPEAKER", "14")),
                   help="VOICEVOX style id (14: 冥鳴ひまり ノーマル); curl $VOICEVOX_URL/speakers lists them")
    return p


def load_dotenv(path: Path) -> list[str]:
    """KEY=VALUE lines of ``path`` into os.environ where the variable is unset or
    empty (the module passes some as "" so .env can set them). Returns the keys set.

    Comments (#), blank lines, ``export KEY=...`` and quoted values are understood;
    nothing is expanded. A missing file is not an error.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    set_keys = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key.replace("_", "").isalnum():
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if not os.environ.get(key):
            os.environ[key] = value
            set_keys.append(key)
    return set_keys


def resolve_defaults(args: argparse.Namespace) -> None:
    """Per-policy defaults. MolmoAct2's consecutive chunks disagree more (its samples
    vary more, and at ~0.5 s per inference a chunk is 16 steps old when it arrives),
    so it cross-fades longer. It re-plans as often as the small flow policy: at 20
    steps the next chunk would arrive after the current one (1 s) has run out."""
    slow = args.policy == "molmoact2"
    if args.execute_steps is None:
        args.execute_steps = 10
    if args.blend_s is None:
        args.blend_s = 0.4 if slow else 0.15
    if args.speed is None:
        args.speed = 0.5 if slow else 1.0
    args.speed = min(max(args.speed, 0.05), 1.0)
    seed = str(args.seed).strip().lower()
    args.seed = None if seed in ("random", "none", "") else int(seed)


def make_assistant(args: argparse.Namespace, shared: web.Shared, log):
    """The voice assistant, or None without presets. Without a ChatGPT sign-in or the
    VOICEVOX engine it runs disabled (the UI says why) so the rest of the node works."""
    from dora_openarm_policy.assistant import (
        Assistant,
        LocalChatGPTBackend,
        LocalReazon,
        LocalWhisper,
        SpeechGate,
        Voicevox,
    )
    from dora_openarm_policy.chatgpt import ChatGPTAuth
    from dora_openarm_policy.presets import Presets

    try:
        presets = Presets.load(Path(args.presets))
    except (OSError, ValueError, KeyError, TypeError) as error:
        log(f"assistant off: presets {args.presets}: {error}")
        return None, []
    backend, why = None, None
    try:
        auth = ChatGPTAuth()
        tts = Voicevox(args.voicevox_url, args.voicevox_speaker)
        if not auth.signed_in:
            why = "not signed in with ChatGPT (run scripts/chatgpt-login)"
        else:
            try:
                version = tts.check()
            except OSError as error:
                why = f"no VOICEVOX engine at {args.voicevox_url} ({error}; scripts/voice starts it)"
            else:
                stt = LocalReazon(log=log) if args.stt_model == "reazonspeech-k2-v2" else LocalWhisper(args.stt_model, log=log)
                backend = LocalChatGPTBackend(auth, args.vlm_model, stt, tts, log=log, gate=SpeechGate())
                log(f"assistant: VOICEVOX {version} at {args.voicevox_url}, speaker {args.voicevox_speaker}")
    except Exception as error:  # noqa: BLE001 - shown in the UI
        why = f"{type(error).__name__}: {error}"
    log(
        f"assistant: {len(presets.items)} presets from {args.presets}; "
        + (
            f"text {args.vlm_model} on the ChatGPT plan ({auth.email or 'signed in'}), "
            f"speech recognition {args.stt_model} here, speech VOICEVOX"
            if backend
            else f"off: {why}"
        )
    )
    return (
        Assistant(shared, presets, backend, log, setup_error=why, voice_log_dir=args.voice_log_dir),
        presets.as_status(),
    )


def main(argv: list[str] | None = None) -> None:
    # Before the parser reads its defaults from the environment. The node runs in
    # the dataflow's directory, the repository root.
    loaded = load_dotenv(Path(os.environ.get("ENV_FILE") or ".env"))
    args = build_parser().parse_args(argv)
    if loaded:
        # Names only: values (the API key) never go to the log.
        print(f"[dora-openarm-policy] .env set {', '.join(sorted(loaded))}", file=sys.stderr, flush=True)
    resolve_defaults(args)
    if not 1 <= args.execute_steps <= 29:
        raise SystemExit("--execute-steps must be 1..29")
    from dora import Node

    shared = web.Shared()
    node = None

    def send(output: str, value: pa.Array, metadata: dict) -> None:
        node.send_output(output, value, metadata)

    policy_node = PolicyNode(args, shared, send)
    # Before the event loop, not beside it: importing torch and loading the
    # checkpoint hold the GIL for seconds, which would stall the IK pass-through
    # (the gate holds with stale_ik) if the loop were already running.
    policy_node.load_policy()
    node = Node()
    server = web.serve(shared, args.host, args.port)
    policy_node.log(
        f"UI on http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}/"
    )
    threading.Thread(target=policy_node.infer_loop, name="policy-infer", daemon=True).start()
    assistant, policy_node.presets_status = make_assistant(args, shared, policy_node.log)
    if assistant is not None:
        threading.Thread(target=assistant.run, name="assistant", daemon=True).start()
    try:
        for event in node:
            if not policy_node.on_event(event):
                break
    finally:
        policy_node.done.set()
        if assistant is not None:
            assistant.done.set()
        shared.close()
        server.shutdown()
        policy_node.log("stopped")


if __name__ == "__main__":
    main()
