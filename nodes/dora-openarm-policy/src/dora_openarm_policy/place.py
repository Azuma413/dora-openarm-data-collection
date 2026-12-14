"""Steer where the left gripper puts the patch, and start the right arm once it has (VLS).

Two guidances of the frozen pi0.5 / small flow policy, in the same way as lift.py
(the gradient of a differentiable reward over the action chunk added to the flow's
velocity at every denoising step, docs/vls.pdf Eq. 5). Nothing is retrained.

1. Placement. The bbox drawn on head_left is projected onto the back: a plane is
   fitted to the head depth inside the bbox and the ray through the bbox's top
   centre meets it. That point, put in arm_origin by the head camera's pose
   (configs/head_camera.json, from scripts/calibrate-head-camera.py), is where
   the left fingertips should touch. Until they do, every chunk is steered so the
   fingertips' position along the back (the component across the back's normal)
   moves toward it; how far the policy reaches toward the back stays its own.

2. Right-arm start. In the demonstrations, once the left gripper holds the patch on
   the back the right hand comes to press it, ending at left wrist + (-4, -4, -14)
   cm (69 of 69 episodes, ~1.5 cm spread) after ~23 cm in ~3.7 s. The policy can
   stall there (the stillness before the right moves is most of its training
   labels at that moment). When the left fingertips touch the back (within
   `contact_m` of the bbox's plane and still), the right wrist is steered along a
   straight line from where it is to that press point, over `duration_s`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Fingertip centre in the wrist-site frame (ee_control_point): the far ends of the
# finger meshes of openarm_bimanual.xml, 16.8 cm out along the site's -z.
FINGERTIP_LOCAL = np.array([-0.0135, 0.0, -0.165])
# Right wrist relative to the left wrist when the right hand presses the patch
# (median over the 69 demonstrations, arm_origin, m).
PRESS_OFFSET = np.array([-0.040, -0.041, -0.141])


@dataclass(frozen=True)
class HeadCamera:
    """Pose of the ZED left camera (x right, y down, z forward) in arm_origin."""

    rot: np.ndarray  # camera -> arm_origin
    pos: np.ndarray  # camera centre in arm_origin
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def load(cls, path: Path) -> HeadCamera:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        k = d["intrinsics"]
        return cls(np.array(d["rot_cam_to_arm"], float), np.array(d["pos_cam_in_arm"], float),
                   k["fx"], k["fy"], k["cx"], k["cy"])

    def with_intrinsics(self, meta: dict) -> HeadCamera:
        """The depth message's own intrinsics, when it carries them."""
        try:
            return HeadCamera(self.rot, self.pos, float(meta["fx"]), float(meta["fy"]),
                              float(meta["cx"]), float(meta["cy"]))
        except (KeyError, TypeError, ValueError):
            return self

    def to_arm(self, p_cam: np.ndarray) -> np.ndarray:
        return self.rot @ p_cam + self.pos

    def to_pixel(self, p_arm: np.ndarray) -> tuple[float, float] | None:
        """head_left pixel (u, v) of a point in arm_origin, None behind the camera."""
        x, y, z = self.rot.T @ (np.asarray(p_arm, float) - self.pos)
        if z < 0.05:
            return None
        return float(self.fx * x / z + self.cx), float(self.fy * y / z + self.cy)


def project_bbox_top(depth_mm: np.ndarray, bbox_px, cam: HeadCamera, top_frac: float = 0.0):
    """(point, normal) in the camera frame: the bbox's top centre (``top_frac`` of the
    height below the top edge) on the plane fitted to the depth inside the bbox.
    None when the bbox holds too little depth. The normal points at the camera."""
    h, w = depth_mm.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox_px)
    xa, xb = int(max(0, np.floor(min(x1, x2)))), int(min(w, np.ceil(max(x1, x2))))
    ya, yb = int(max(0, np.floor(min(y1, y2)))), int(min(h, np.ceil(max(y1, y2))))
    if xb - xa < 4 or yb - ya < 4:
        return None
    d = depth_mm[ya:yb, xa:xb].astype(np.float64) / 1000.0
    v, u = np.mgrid[ya:yb, xa:xb]
    ok = d > 0
    if ok.sum() < 50:
        return None
    pts = np.stack(
        [(u[ok] - cam.cx) / cam.fx * d[ok], (v[ok] - cam.cy) / cam.fy * d[ok], d[ok]], axis=1
    )
    c = np.median(pts, axis=0)
    n = np.array([0.0, 0.0, -1.0])
    for _ in range(3):  # a robust plane: refit on the 80 % closest points
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        n = vt[2]
        r = np.abs((pts - c) @ n)
        keep = r <= max(0.004, float(np.quantile(r, 0.8)))
        c = pts[keep].mean(axis=0)
    if n @ c > 0:
        n = -n
    py = min(y1, y2) + top_frac * abs(y2 - y1)
    ray = np.array([((x1 + x2) / 2 - cam.cx) / cam.fx, (py - cam.cy) / cam.fy, 1.0])
    denom = n @ ray
    if abs(denom) < 1e-6:
        return None
    return ray * (n @ c) / denom, n


@dataclass(frozen=True)
class PlaceParams:
    top_frac: float = 0.1  # how far below the bbox's top edge the fingertips aim
    # Kinematic closed loop over 4 demonstration approaches (5 s, re-planning every
    # 10 steps), with consistency_reward: consecutive chunks 0.058 rad apart (unguided
    # 0.045; the squared along-the-back reward that shook the robot 0.155), fingertips
    # 3.2 / 7.6 / 1.7 / 3.1 cm from the target along the back (unguided 8.4 / 13.3 /
    # 4.0 / 6.8). 1.0 gets closer but chunks go 0.130 rad apart.
    guidance: float = 0.8
    refine: int = 2
    # Line up first: aim standoff_m in front of the target until the fingertips are
    # within align_m of it along the back, then press. On the robot (0.5, no stand-off)
    # they touched 5.5 cm off the target. Kinematic closed loop, 4 approaches, 0.8 with
    # a 3 cm stand-off: along the back 3.2 / 4.8 / 1.4 / 2.1 cm after 7 s (0.5 without:
    # 4.3 / 8.9 / 1.6 / 3.7), 2.2 cm where one touched (5.0), consecutive chunks as
    # far apart as without (0.075 rad). A stronger pull near the back instead
    # (near_gain 3-6) made them 0.12-0.16 rad apart: not used.
    standoff_m: float = 0.03
    align_m: float = 0.015
    # Contact before lining up counts once the fingertips have stayed on the back this
    # long, so the right arm is not kept waiting for good.
    unaligned_contact_s: float = 2.0
    # The fingertips have touched when within contact_m of the back's plane at the
    # target (or past it), with the left wrist still for still_s.
    # The fingertips count as on the back once they are this far past its plane (m,
    # negative: into it) and still. The head camera's pose is good to ~1.5 cm: with
    # +3 cm here, fingertips hovering 0.1-1.5 cm off the back counted as touching, the
    # placement steering stopped and the patch was never pressed on. In the recorded
    # runs where it was pressed on, the fingertips reached -0.4 to -0.8 cm.
    contact_m: float = -0.003
    # How far past the back's plane the placement steering aims, so the press is firm
    # whatever that ~1.5 cm error (the joint impedance bounds the force).
    press_m: float = 0.025
    still_speed: float = 0.03  # m/s
    still_s: float = 0.3


@dataclass
class PlaceTarget:
    point: np.ndarray  # fingertip target, arm_origin
    normal: np.ndarray  # the back's normal there, toward the robot, arm_origin
    cam_point: np.ndarray
    bbox_px: tuple

    def distances(self, tip: np.ndarray) -> tuple[float, float]:
        """(along the back, out of the back) of a fingertip position, m."""
        d = tip - self.point
        normal = float(d @ self.normal)
        return float(np.linalg.norm(d - normal * self.normal)), normal


def make_target(depth_mm, bbox_px, cam: HeadCamera, params: PlaceParams) -> PlaceTarget | None:
    hit = project_bbox_top(depth_mm, bbox_px, cam, params.top_frac)
    if hit is None:
        return None
    p, n = hit
    return PlaceTarget(cam.to_arm(p), cam.rot @ n, p, tuple(float(v) for v in bbox_px))


def _pseudo_huber(d_cm):
    """sqrt(1 + d^2) - 1 of a distance in cm: quadratic within ~1 cm, then linear, so the
    gradient (the push on the flow) never exceeds 1 per cm however far the target is.
    A squared distance pushes in proportion to the distance, and from 10 cm away that
    bent consecutive chunks 0.2-0.4 rad apart (10-40x the unguided policy): the arm shook."""
    import torch

    return torch.sqrt(1.0 + d_cm**2) - 1.0


def place_reward(
    fk,
    target: PlaceTarget,
    weights: np.ndarray,
    press_m: float = 0.01,
    near_gain: float = 0.0,
    near_m: float = 0.08,
    standoff_m: float = 0.0,
):
    """R(actions): minus the mean pseudo-Huber distance (cm) of the left fingertips from the
    target point pushed press_m into the back, over the chunk steps (weights); the
    fingertips are led to touch it, not only to line up with it. actions (1, H, 16) unnormalized.

    ``near_gain``: an extra pseudo-Huber term on the distance along the back, weighted up
    to near_gain at chunk steps whose fingertips are on the back and fading to 0 at
    near_m off it. On the robot the fingertips touched 5.5 cm from the target: the line-up
    has to finish before the touch, without bending the approach from far away. The
    weight is taken from the fingertips without its gradient, so it only says how
    much, never which way."""
    import torch

    # standoff_m > 0: aim that far in front of the target (lining up before the touch);
    # otherwise press_m into the back.
    aim = target.point + (standoff_m if standoff_m > 0 else -press_m) * target.normal

    def reward(actions):
        tip = fk.torch_point("left", actions[0, :, 8:15], FINGERTIP_LOCAL)
        d = (tip - torch.as_tensor(aim, dtype=tip.dtype)) / 0.01
        w = torch.as_tensor(weights, dtype=tip.dtype)
        cost = _pseudo_huber(torch.linalg.norm(d, dim=-1))
        if near_gain > 0:
            n = torch.as_tensor(target.normal, dtype=tip.dtype)
            off_m = ((tip - torch.as_tensor(target.point, dtype=tip.dtype)) @ n).detach()
            near = near_gain * torch.clamp(1.0 - off_m / near_m, 0.0, 1.0)
            along = d - (d @ n).unsqueeze(-1) * n
            cost = cost + near * _pseudo_huber(torch.linalg.norm(along, dim=-1))
        return -(w * cost).sum() / w.sum().clamp_min(1e-6)

    return reward


def aligned_previous(prev_chunk: np.ndarray | None, prev_t: float | None, t_obs: float, n: int, step_s: float):
    """(steps of the previous chunk at this chunk's step times (n, D), mask (n,)): where the
    two overlap in time. None without a previous chunk."""
    if prev_chunk is None or prev_t is None:
        return None
    shift = (t_obs - prev_t) / step_s
    idx = np.arange(n) + shift
    mask = (idx >= -1e-6) & (idx <= len(prev_chunk) - 1 + 1e-6)  # times are float sums
    if not mask.any():
        return None
    lo = np.clip(np.floor(idx).astype(int), 0, len(prev_chunk) - 1)
    hi = np.clip(lo + 1, 0, len(prev_chunk) - 1)
    frac = np.clip(idx - lo, 0, 1)[:, None]
    return prev_chunk[lo] * (1 - frac) + prev_chunk[hi] * frac, mask


def consistency_reward(previous, joints=(*range(0, 7), *range(8, 15)), rad_scale: float = 0.05):
    """R(actions): minus the mean pseudo-Huber difference (in units of rad_scale) between this
    chunk's arm joints and the previous chunk's at the same times. Steering bends every chunk;
    without this, consecutive chunks went 0.2-0.4 rad apart and the arm shook."""
    import torch

    ref, mask = previous
    cols = list(joints)

    def reward(actions):
        a = actions[0][:, cols]
        r = torch.as_tensor(ref[:, cols], dtype=a.dtype)
        m = torch.as_tensor(mask.astype(float), dtype=a.dtype)
        d = torch.linalg.norm((a - r) / rad_scale, dim=-1)
        return -(m * _pseudo_huber(d)).sum() / m.sum().clamp_min(1.0)

    return reward


def combine(*rewards):
    """The sum of rewards (None entries skipped)."""
    parts = [r for r in rewards if r is not None]

    def reward(actions):
        return sum(r(actions) for r in parts)

    return reward


class ContactDetector:
    """Have the left fingertips reached the back at the target, and stopped?"""

    def __init__(self, params: PlaceParams) -> None:
        self.params = params
        self._hist: list[tuple[float, np.ndarray]] = []
        self.last: dict = {}

    def reset(self) -> None:
        self._hist.clear()
        self.last = {}

    def update(self, now: float, tip: np.ndarray, wrist: np.ndarray, target: PlaceTarget) -> bool:
        p = self.params
        self._hist.append((now, np.asarray(wrist, float)))
        self._hist = [h for h in self._hist if now - h[0] <= p.still_s + 0.2]
        along, out = target.distances(tip)
        old = next((h for h in self._hist if now - h[0] <= p.still_s), None)
        span = now - old[0] if old else 0.0
        moved = max(float(np.linalg.norm(h[1] - old[1])) for h in self._hist if h[0] >= old[0]) if old else 0.0
        still = span >= p.still_s * 0.9 and moved <= p.still_speed * span
        self.last = {"along_cm": round(along * 100, 1), "out_cm": round(out * 100, 1), "still": still}
        return still and out <= p.contact_m


@dataclass(frozen=True)
class RightStartParams:
    duration_s: float = 3.7  # the demonstrations' median approach
    # Offline at 9 demonstration waits: 3.7 cm toward the press point in the first
    # second (unguided -0.2), left arm changed 0.05 rad at most, consecutive chunks
    # 0.049 rad apart (unguided 0.023). 4.0 makes them 0.24 rad apart.
    guidance: float = 2.0
    refine: int = 2
    done_m: float = 0.03  # stop steering once the right wrist is this close to the press point


@dataclass
class RightStartPlan:
    t0: float
    start: np.ndarray  # right wrist at the trigger
    goal: np.ndarray  # left wrist at the trigger + PRESS_OFFSET
    params: RightStartParams = field(default_factory=RightStartParams)

    def target(self, t: float) -> np.ndarray:
        a = min(max((t - self.t0) / self.params.duration_s, 0.0), 1.0)
        return self.start + (self.goal - self.start) * a

    def step_targets(self, t_obs: float, n: int, step_s: float) -> tuple[np.ndarray, np.ndarray]:
        times = t_obs + np.arange(n) * step_s
        return np.ones(n), np.stack([self.target(t) for t in times])


def right_start_reward(fk, targets: np.ndarray, weights: np.ndarray):
    """R(actions): minus the mean pseudo-Huber distance (cm) of the right wrist from the plan's targets."""
    import torch

    def reward(actions):
        wrist = fk.torch_wrist("right", actions[0, :, 0:7])
        err = (wrist - torch.as_tensor(targets, dtype=wrist.dtype)) / 0.01
        w = torch.as_tensor(weights, dtype=wrist.dtype)
        return -(w * _pseudo_huber(torch.linalg.norm(err, dim=-1))).sum() / w.sum().clamp_min(1e-6)

    return reward



# -- keeping the right hand's strokes on the patch --------------------------------------
#
# After the left gripper has put the patch on the back and lifted, the demonstrator's
# right hand strokes the patch below the left fingertips' contact point (the patch's
# top edge): over 23 demonstrations, with the right fingertips on the back, 3.5-8.8 cm
# below it (10-90 %, median 6.3). On the robot the policy stroked at its height
# (median 0.0 cm, up to 2.2 cm above), caught the top edge and peeled the patch off.
# stroke_reward pulls the right fingertips back into that band wherever the chunk
# has them near the back; inside the band, and away from the back, it is zero.

STROKE_BAND_M = (-0.088, -0.035)  # below the anchor: the demonstrations' 10-90 %
STROKE_NEAR_M = 0.03  # "on the back": within this of the back's plane at the target


def stroke_reward(fk, anchor: np.ndarray, weights: np.ndarray, band=STROKE_BAND_M):
    """R(actions): minus the mean pseudo-Huber distance (cm) of the right fingertips' height
    from the band [anchor_z + band[0], anchor_z + band[1]] (zero inside it), over the chunk
    steps (weights); actions (1, H, 16) unnormalized.

    Shaped like place_reward, which steers the left arm without shaking it: every step
    counts, smoothly. A first version weighed only the steps it judged near the back, all
    or nothing, so it pulled single steps down and the chunks jumped 0.4-0.6 rad from one
    step to the next (the gate held the arm)."""
    import torch

    lo, hi = float(anchor[2]) + band[0], float(anchor[2]) + band[1]

    def reward(actions):
        z = fk.torch_point("right", actions[0, :, 0:7], FINGERTIP_LOCAL)[:, 2]
        outside = (torch.clamp(z - hi, min=0.0) + torch.clamp(lo - z, min=0.0)) / 0.01  # cm
        w = torch.as_tensor(weights, dtype=z.dtype)
        return -(w * _pseudo_huber(outside)).sum() / w.sum().clamp_min(1e-6)

    return reward

