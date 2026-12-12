"""Shared preprocessing for the pi0.5 OpenArm compress-patch policy (training and inference).

Everything the robot-side inference must reproduce exactly lives here: image resizing and
letterboxing, the bbox overlay, bbox features, state/action normalisation, the static-interval
trimming rule used to build the training timeline, and the proprio-history sampler.
"""

from __future__ import annotations

import hashlib

import cv2
import numpy as np

FPS = 30
HORIZON = 30  # action chunk length (steps at 30 Hz = 1 s)
ACT_DIM = 16  # [right j1..j7, right gripper, left j1..j7, left gripper]
GRIPPER_DIMS = (7, 15)
ARM_DIMS = [i for i in range(ACT_DIM) if i not in GRIPPER_DIMS]
ARM_JOINTS = {"right": list(range(0, 7)), "left": list(range(8, 15))}
IMAGE_SIZE = 224
# Content size of each camera after an aspect-preserving resize to a 224 px long side.
CAMERA_HW = {"head_left": (126, 224), "wrist_right": (140, 224)}
CAMERA_SRC_WH = {"head_left": (1280, 720), "wrist_right": (960, 600)}
BBOX_REF = (1280.0, 720.0)  # bbox coordinates are head_left pixels at 1280x720
BBOX_COLOR = (0, 255, 0)  # RGB
BBOX_THICKNESS = 2  # px at the 224 px wide head image
DEFAULT_TASK_TEMPLATE = "Apply the compress patch at the location marked by the {color} box."
DEFAULT_COLOR_NAME = "green"

# Proprio memory (AIRoA-0 style): up to 10 past measured states, newest first, each with its age.
HISTORY_SLOTS = 10
HISTORY_RATES_HZ = (5.0, 8.0, 10.0, 12.0, 15.0)
HISTORY_DROP_PROB = 0.25
HISTORY_SEED = 42
HISTORY_EVAL_RATE_HZ = 10.0

# Static-interval trimming, judged on what the policy sees: a hold is a run where every arm
# joint of the MEASURED state (observation.state) stays within STATIC_DRIFT_TOL of the run's
# first frame. Holds longer than STATIC_MAX_FRAMES are cut to that length (keeping their
# beginning and end). The cap is the number of chunk steps the robot executes before it
# re-plans (10): from a still input the next 10 training steps then (almost) always move, so the
# policy does not learn chunks that leave its own input unchanged and get re-planned forever.
# The commanded joints are not used: while the hands press the patch the commands keep creeping
# into the body although the arms (and the images) do not move.
STATIC_DRIFT_TOL = 1e-2  # rad, max over the 14 arm joints from the hold's first frame
STATIC_MAX_FRAMES = 10  # frames (0.33 s), the steps executed per re-plan (dora-openarm-policy EXECUTE_STEPS)


def task_instruction(color: str = DEFAULT_COLOR_NAME, template: str = DEFAULT_TASK_TEMPLATE) -> str:
    return template.format(color=color)


def resize_camera(image_rgb: np.ndarray, camera: str) -> np.ndarray:
    """Raw camera frame (H, W, 3) uint8 RGB -> aspect-preserving 224 px long-side content.

    Accepts the recorded resolution (head_left 1280x720, wrist_right 960x600), another size with
    the same aspect ratio, or the already-resized content; anything else (e.g. a side-by-side stereo
    frame) is rejected because the bbox and the training images would no longer line up."""
    h, w = CAMERA_HW[camera]
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError(f"{camera}: expected HxWx3 uint8 RGB, got {image_rgb.shape} {image_rgb.dtype}")
    if image_rgb.shape[:2] == (h, w):
        return np.ascontiguousarray(image_rgb)
    sw, sh = CAMERA_SRC_WH[camera]
    if abs(image_rgb.shape[1] / image_rgb.shape[0] - sw / sh) > 0.01:
        raise ValueError(f"{camera}: aspect {image_rgb.shape[1]}x{image_rgb.shape[0]} differs from the recorded {sw}x{sh}")
    return cv2.resize(image_rgb, (w, h), interpolation=cv2.INTER_AREA)


def letterbox(content: np.ndarray) -> np.ndarray:
    """(h, w, 3) uint8 with max(h, w) == 224 -> (224, 224, 3), centred, black padding."""
    h, w = content.shape[:2]
    out = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
    y, x = (IMAGE_SIZE - h) // 2, (IMAGE_SIZE - w) // 2
    out[y:y + h, x:x + w] = content
    return out


def draw_bbox(head_content: np.ndarray, bbox_xyxy_1280: np.ndarray) -> np.ndarray:
    """Draw the target box on the resized head_left content (126x224)."""
    out = np.ascontiguousarray(head_content).copy()
    b = np.asarray(bbox_xyxy_1280, np.float32)
    if b.shape != (4,) or not np.all(np.isfinite(b)):
        return out
    h, w = out.shape[:2]
    sx, sy = w / BBOX_REF[0], h / BBOX_REF[1]
    p1 = (int(round(b[0] * sx)), int(round(b[1] * sy)))
    p2 = (int(round(b[2] * sx)), int(round(b[3] * sy)))
    cv2.rectangle(out, p1, p2, BBOX_COLOR, BBOX_THICKNESS, lineType=cv2.LINE_AA)
    return out


def bbox_features(bbox_xyxy_1280) -> np.ndarray:
    """(..., 4) px -> normalised [cx, cy, w, h] in [0, 1]."""
    b = np.asarray(bbox_xyxy_1280, np.float32)
    cx = (b[..., 0] + b[..., 2]) / 2 / BBOX_REF[0]
    cy = (b[..., 1] + b[..., 3]) / 2 / BBOX_REF[1]
    w = (b[..., 2] - b[..., 0]) / BBOX_REF[0]
    h = (b[..., 3] - b[..., 1]) / BBOX_REF[1]
    return np.stack([cx, cy, w, h], -1).astype(np.float32)


class Normalizer:
    """q01/q99 -> [-1, 1], clipped (gripper action dims are constant, q01 == q99)."""

    def __init__(self, q01, q99):
        self.lo = np.asarray(q01, np.float32)
        self.hi = np.asarray(q99, np.float32)
        self.span = np.maximum(self.hi - self.lo, 1e-6)

    def norm(self, x):
        return np.clip(2 * (np.asarray(x, np.float32) - self.lo) / self.span - 1, -1.0, 1.0).astype(np.float32)

    def unnorm(self, y):
        return ((np.asarray(y, np.float32) + 1) / 2 * self.span + self.lo).astype(np.float32)

    def to_json(self):
        return {"q01": self.lo.tolist(), "q99": self.hi.tolist()}

    @classmethod
    def from_json(cls, d):
        return cls(d["q01"], d["q99"])


# ---------------------------------------------------------------------------------------------
# training timeline


def static_runs(state_ep: np.ndarray):
    """Holds of the measured state: consecutive runs in which every arm joint stays within
    STATIC_DRIFT_TOL of the run's first frame (each run starts where the previous one left that
    band). Returns (start, length) in episode-local frame indices, runs of any length."""
    x = state_ep[:, ARM_DIMS]
    runs, start = [], 0
    for t in range(1, len(x) + 1):
        if t == len(x) or np.abs(x[t] - x[start]).max() >= STATIC_DRIFT_TOL:
            runs.append((start, t - start))
            start = t
    return runs


def trimmed_keep_mask(state_ep: np.ndarray, max_frames: int = STATIC_MAX_FRAMES) -> np.ndarray:
    """Keep mask for one episode: every hold of the measured state longer than `max_frames` is
    cut to `max_frames` frames, keeping its beginning and its end. Cutting can join a hold with
    a neighbouring one, so this repeats on the trimmed sequence until no hold is longer."""
    kept = np.arange(len(state_ep))
    head = (max_frames + 1) // 2
    tail = max_frames - head
    while True:
        drop = np.zeros(len(kept), bool)
        for s, n in static_runs(state_ep[kept]):
            if n > max_frames:
                drop[s + head:s + n - tail] = True
        if not drop.any():
            break
        kept = kept[~drop]
    keep = np.zeros(len(state_ep), bool)
    keep[kept] = True
    return keep


# ---------------------------------------------------------------------------------------------
# Proprio history sampling, ported from AIRoA-0 (Apache-2.0, Copyright 2026 AI Robot Association):
# vendor/openpi/src/openpi/shared/proprio_frequency.py at github.com/airoa-org/AIRoA-0 (ab9c7ec).
# Same recipe as its post-training config: 10 slots, rates 5/8/10/12/15 Hz, dropout 0.25,
# seed 42, no interpolation (the latest measured state at or before each target, with its TRUE age).


def sample_history_schedule(*, slots, rates_hz, dropout, seed, episode, frame):
    """Deterministic per-(episode, frame) rate and number of filled slots (0 = history dropped)."""
    digest = hashlib.sha256(f"proprio-frequency-v2:{seed}:{episode}:{frame}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    rate = float(rng.choice(rates_hz))
    count = 0 if rng.random() < dropout else int(rng.integers(1, slots + 1))
    return rate, count


def resampling_plan(past_times, now, *, interval, slots, count, interpolate=False):
    """No extrapolation; brackets use strictly past observations only.

    If a target lacks a right bracket, retain its recent measured left sample
    and its TRUE age. Do not pretend sample-and-hold is a fresh measurement.
    Returns per slot None or (lo, hi, fraction, age_seconds)."""
    times = np.asarray(past_times, np.float64)
    if (
        not np.isfinite(times).all()
        or not np.isfinite(now)
        or np.any(np.diff(times) <= 0)
        or np.any(times >= now)
        or interval <= 0
        or not 0 <= count <= slots
    ):
        raise ValueError("Invalid causal history time grid")
    result = []
    used = set()
    for i in range(slots):
        target = now - (i + 1) * interval
        lo = int(np.searchsorted(times, target + 1e-7, side="right")) - 1
        if i >= count or lo < 0 or target - times[lo] > interval + 1e-7:
            result.append(None)
            continue
        hi = lo
        fraction = 0.0
        if (
            interpolate
            and lo + 1 < len(times)
            and times[lo] < target - 1e-7
            and times[lo + 1] - times[lo] <= 2 * interval + 1e-7
        ):
            hi = lo + 1
            fraction = float((target - times[lo]) / (times[hi] - times[lo]))
        if hi == lo and lo in used:
            result.append(None)
            continue
        if hi == lo:
            used.add(lo)
        age = now - (target if hi != lo else times[lo])
        result.append((lo, hi, fraction, float(age)))
    return result


def gather_history(times, states, now, rate_hz, count, slots=HISTORY_SLOTS):
    """Measured states strictly before `now` -> (history (slots, D), ages (slots,), mask (slots,))."""
    times = np.asarray(times, np.float64)
    # bound the search to the largest window the sampler can use (as AIRoA-0's data loader does)
    off = max(0, int(np.searchsorted(times, now - (slots + 1) / rate_hz)) - 1)
    plan = resampling_plan(times[off:], now, interval=1.0 / rate_hz, slots=slots, count=count)
    hist = np.zeros((slots, ACT_DIM), np.float32)
    ages = np.zeros(slots, np.float32)
    mask = np.zeros(slots, bool)
    for k, entry in enumerate(plan):
        if entry is not None:
            hist[k], ages[k], mask[k] = states[off + entry[0]], entry[3], True
    return hist, ages, mask


class ProprioHistory:
    """Robot-side buffer of measured joint states for the proprio memory.

    Call `push(t, state)` with every measured state (t: monotonic seconds) and `query(t_now)` when
    the policy is queried: (states (10, 16), ages (10,), mask (10,)), newest first, all 10 slots
    requested at `rate_hz` (5-15 Hz were trained), using only states measured before `t_now`."""

    def __init__(self, rate_hz: float = 10.0, slots: int = HISTORY_SLOTS, horizon_s: float = 5.0):
        if not HISTORY_RATES_HZ[0] <= rate_hz <= HISTORY_RATES_HZ[-1]:
            raise ValueError(f"rate_hz must be within the trained range {HISTORY_RATES_HZ[0]}-{HISTORY_RATES_HZ[-1]} Hz")
        self.rate, self.slots, self.horizon = rate_hz, slots, horizon_s
        self.t: list[float] = []
        self.s: list[np.ndarray] = []

    def reset(self):
        self.t.clear()
        self.s.clear()

    def push(self, t: float, state):
        if self.t and t <= self.t[-1]:
            return  # keep the clock strictly increasing (duplicate or out-of-order sample)
        self.t.append(float(t))
        self.s.append(np.asarray(state, np.float32).copy())
        while self.t and self.t[0] < t - self.horizon:
            self.t.pop(0)
            self.s.pop(0)

    def query(self, t_now: float):
        n = int(np.searchsorted(np.asarray(self.t), t_now, side="left"))  # strictly past only
        if n == 0:
            return (np.zeros((self.slots, ACT_DIM), np.float32), np.zeros(self.slots, np.float32),
                    np.zeros(self.slots, bool))
        return gather_history(self.t[:n], np.stack(self.s[:n]), t_now, self.rate, self.slots, self.slots)
