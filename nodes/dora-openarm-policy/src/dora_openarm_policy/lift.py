"""Lift the left arm off the patch once the right arm holds it down (VLS steering).

In the demonstrations the patch is released like this: the left gripper holds the
patch on the back, the right hand comes to press it (it stops ~12 cm below the left
wrist, a few cm to the side), and with both hands still for about a second the left
wrist rises 2-3 cm and pulls away. The policy often stalls right there. This module
detects that moment and steers the small flow policy, for one second, to lift the
left wrist straight up 10 cm, the way VLS (Liu et al., "Steering Pretrained Robot
Policies via Vision-Language Models", 2026; docs/vls.pdf) steers a frozen flow
policy: the gradient of a differentiable reward over the action chunk is added to
the flow's velocity at every denoising step (v' = v + lambda * dR/da, Eq. 5).

* ArmFK            forward kinematics of the wrist centers (ee_control_point) in the
                   arm_origin frame, from openarm_mujoco's MJCF: numpy (MuJoCo) for
                   measured joints, torch (differentiable) for the action chunk.
* PressDetector    the stage switch: both wrists still for still_s, the right one
                   below the left by drop_min..drop_max and within reach_xy of it.
* LiftPlan         from the trigger: the left wrist's target rises height_m over
                   duration_s, straight up from where it was; no guidance after.
* lift_reward      the reward over a chunk whose steps fall in the plan's window.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass

import numpy as np

SIDES = ("right", "left")
ORIGIN_SITE = "arm_origin"


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class ArmFK:
    """Wrist-center positions from joint angles, in the arm_origin frame (x forward,
    y left, z up), from the bimanual MJCF. Nothing is copied: the chain is read
    from the model, and ``check`` compares the torch chain with MuJoCo."""

    def __init__(self, xml_path: str | None = None) -> None:
        import mujoco

        if xml_path is None:
            from openarm_mujoco.v2 import asset_path

            xml_path = str(asset_path("openarm_bimanual.xml"))
        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._adr = {}
        for side in SIDES:
            joints = [
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"openarm_{side}_joint{i}")
                for i in range(1, 8)
            ]
            if min(joints) < 0:
                raise ValueError(f"{xml_path}: no openarm_{side}_joint1..7")
            self._adr[side] = [int(m.jnt_qposadr[j]) for j in joints]
        mujoco.mj_kinematics(m, self.data)
        origin = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, ORIGIN_SITE)
        self._origin_pos = self.data.site_xpos[origin].copy()
        self._origin_rot = self.data.site_xmat[origin].reshape(3, 3).copy()
        self._chains = {side: self._chain(side) for side in SIDES}
        self._site_rot = {
            side: _quat_to_matrix(
                m.site_quat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_ee_control_point")]
            )
            for side in SIDES
        }

    def _chain(self, side: str) -> dict:
        """Static transforms and hinge axes from the world to the side's wrist site."""
        mujoco, m = self.mujoco, self.model
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_ee_control_point")
        bodies = []
        b = int(m.site_bodyid[site])
        while b != 0:
            bodies.append(b)
            b = int(m.body_parentid[b])
        bodies.reverse()
        joint_index = {adr: i for i, adr in enumerate(self._adr[side])}
        steps = []
        for b in bodies:
            joints = []
            for j in range(int(m.body_jntadr[b]), int(m.body_jntadr[b]) + int(m.body_jntnum[b])):
                adr = int(m.jnt_qposadr[j])
                if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or adr not in joint_index:
                    raise ValueError(f"unexpected joint {j} on the {side} wrist chain")
                joints.append((joint_index[adr], m.jnt_axis[j].copy(), m.jnt_pos[j].copy()))
            steps.append((m.body_pos[b].copy(), _quat_to_matrix(m.body_quat[b]), joints))
        return {"steps": steps, "site_pos": m.site_pos[site].copy()}

    # -- numpy (MuJoCo) -------------------------------------------------------

    def wrists(self, q16: np.ndarray) -> dict[str, np.ndarray]:
        """{side: xyz} of the wrist centers for 16 joint values (right 8, left 8)."""
        q16 = np.asarray(q16, np.float64)
        for offset, side in ((0, "right"), (8, "left")):
            self.data.qpos[self._adr[side]] = q16[offset : offset + 7]
        self.mujoco.mj_kinematics(self.model, self.data)
        out = {}
        for side in SIDES:
            site = self.mujoco.mj_name2id(
                self.model, self.mujoco.mjtObj.mjOBJ_SITE, f"{side}_ee_control_point"
            )
            out[side] = (self.data.site_xpos[site] - self._origin_pos) @ self._origin_rot
        return out

    # -- torch (differentiable) ----------------------------------------------

    def point(self, q16: np.ndarray, side: str, local: np.ndarray) -> np.ndarray:
        """xyz in arm_origin of a point fixed in the side's wrist-site frame (e.g. a fingertip)."""
        self.wrists(q16)  # poses the model
        site = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_SITE, f"{side}_ee_control_point")
        world = self.data.site_xpos[site] + self.data.site_xmat[site].reshape(3, 3) @ np.asarray(local, float)
        return (world - self._origin_pos) @ self._origin_rot

    def points(self, q16: np.ndarray, side: str, locals_: np.ndarray) -> np.ndarray:
        """(n, 3) arm_origin xyz of n points fixed in the side's wrist-site frame."""
        self.wrists(q16)
        site = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_SITE, f"{side}_ee_control_point")
        rot = self.data.site_xmat[site].reshape(3, 3)
        world = self.data.site_xpos[site] + np.asarray(locals_, float) @ rot.T
        return (world - self._origin_pos) @ self._origin_rot

    def points_jacobian(self, q16: np.ndarray, side: str, locals_: np.ndarray, eps: float = 1e-4):
        """(points (n, 3), d points / d joints (3n, 7)) of the side's 7 joints, by central
        differences (the model is posed 15 times)."""
        q16 = np.asarray(q16, np.float64)
        offset = 0 if side == "right" else 8
        base = self.points(q16, side, locals_)
        jac = np.zeros((base.size, 7))
        for i in range(7):
            plus, minus = q16.copy(), q16.copy()
            plus[offset + i] += eps
            minus[offset + i] -= eps
            jac[:, i] = (self.points(plus, side, locals_) - self.points(minus, side, locals_)).ravel() / (2 * eps)
        return base, jac

    def torch_point(self, side: str, q7, local):
        """(..., 7) joint angles -> (..., 3) arm_origin xyz of `local` (wrist-site frame); differentiable."""
        return self.torch_wrist(side, q7, local=local)

    def torch_wrist(self, side: str, q7, local=None):
        """(..., 7) joint angles -> (..., 3) wrist center in arm_origin; differentiable.
        ``local``: a point in the wrist-site frame to return instead of its origin."""
        import torch

        dtype, device = q7.dtype, q7.device
        t = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
        shape = q7.shape[:-1]
        rot = t(np.eye(3)).expand(*shape, 3, 3)
        pos = t(np.zeros(3)).expand(*shape, 3)
        for body_pos, body_rot, joints in self._chains[side]["steps"]:
            pos = pos + (rot @ t(body_pos).unsqueeze(-1)).squeeze(-1)
            rot = rot @ t(body_rot)
            for index, axis, joint_pos in joints:
                angle = q7[..., index]
                r = _rodrigues(torch, t(axis), angle)
                # A hinge at joint_pos: p -> joint_pos + R (p - joint_pos), in the body frame.
                offset = t(joint_pos) - (r @ t(joint_pos).unsqueeze(-1)).squeeze(-1)
                pos = pos + (rot @ offset.unsqueeze(-1)).squeeze(-1)
                rot = rot @ r
        world = pos + (rot @ t(self._chains[side]["site_pos"]).unsqueeze(-1)).squeeze(-1)
        if local is not None:
            # The site's frame is its body's (site_quat is identity in the MJCF; check()
            # covers the origin, test_place covers this offset against MuJoCo).
            world = world + (rot @ t(self._site_rot[side] @ np.asarray(local, float)).unsqueeze(-1)).squeeze(-1)
        return (world - t(self._origin_pos)) @ t(self._origin_rot)

    def check(self, trials: int = 20, seed: int = 0) -> float:
        """Max |torch - MuJoCo| over random joint angles, metres."""
        import torch

        rng = np.random.default_rng(seed)
        worst = 0.0
        for _ in range(trials):
            q16 = rng.uniform(-1.0, 1.0, 16)
            ref = self.wrists(q16)
            for offset, side in ((0, "right"), (8, "left")):
                got = self.torch_wrist(
                    side, torch.tensor(q16[offset : offset + 7], dtype=torch.float64)
                ).numpy()
                worst = max(worst, float(np.abs(got - ref[side]).max()))
        return worst


def _rodrigues(torch, axis, angle):
    """Rotation matrices about a unit axis by angle (any batch shape)."""
    axis = axis / torch.linalg.norm(axis)
    x, y, z = axis[0], axis[1], axis[2]
    c, s = torch.cos(angle), torch.sin(angle)
    one = 1 - c
    rows = [
        [c + x * x * one, x * y * one - z * s, x * z * one + y * s],
        [y * x * one + z * s, c + y * y * one, y * z * one - x * s],
        [z * x * one - y * s, z * y * one + x * s, c + z * z * one],
    ]
    return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)


@dataclass(frozen=True)
class LiftParams:
    height_m: float = 0.10
    duration_s: float = 1.0
    # The stage switch, from the demonstrations' release moments (69 episodes):
    # right wrist 9..15 cm below the left (median 12), 5 cm apart horizontally
    # (median), both still (0.000 m/s median) for ~1.3 s before the left moves.
    still_speed: float = 0.02  # m/s
    still_s: float = 0.5
    # Then wait this long with the right hand at the press point before lifting
    # (0: lift as soon as the press is seen, as before).
    hold_s: float = 0.0
    drop_min: float = 0.07  # right wrist below the left by at least...
    drop_max: float = 0.18  # ...and at most
    reach_xy: float = 0.15
    # Guidance: v' = v + guidance * dR/da (normalized actions), repeated refine
    # times per denoising step (VLS's inner MCMC updates), xy held with xy_weight.
    # Measured on 8 recorded press moments: unguided the left wrist rises 1.0 cm in
    # 1 s; 0.1 x 4 gives +8.7 cm (target 9.7 cm at the chunk's last step in the
    # window), 1.1 cm sideways, the right arm unchanged (0.014 rad). Stronger
    # guidance (0.3) starts moving the right arm and sideways (5.6 cm).
    guidance: float = 0.1
    refine: int = 4
    xy_weight: float = 1.0


class PressDetector:
    """Has the right hand been holding the patch down long enough? (VLS stage switch)"""

    def __init__(self, params: LiftParams) -> None:
        self.params = params
        self._history: collections.deque = collections.deque()
        self._pressed_since: float | None = None
        self.last: dict = {}

    def reset(self) -> None:
        self._history.clear()
        self._pressed_since = None

    def update(self, now: float, right: np.ndarray, left: np.ndarray) -> bool:
        p = self.params
        self._history.append((now, np.asarray(right, float), np.asarray(left, float)))
        while self._history and now - self._history[0][0] > p.still_s + 0.25:
            self._history.popleft()
        dz = float(right[2] - left[2])
        dxy = float(np.hypot(right[0] - left[0], right[1] - left[1]))
        at_press = -p.drop_max <= dz <= -p.drop_min and dxy <= p.reach_xy
        if not at_press:
            self._pressed_since = None
        old = next((h for h in self._history if now - h[0] <= p.still_s), None)
        span = now - old[0] if old else 0.0
        still = False
        if old is not None and span >= p.still_s * 0.9:
            moved_r = float(np.max([np.linalg.norm(h[1] - old[1]) for h in self._history if h[0] >= old[0]]))
            moved_l = float(np.max([np.linalg.norm(h[2] - old[2]) for h in self._history if h[0] >= old[0]]))
            still = moved_r <= p.still_speed * span and moved_l <= p.still_speed * span
        # The press starts once both hands are still at the press point, and lasts
        # while the right hand stays there (it may rub the patch on meanwhile).
        if at_press and still and self._pressed_since is None:
            self._pressed_since = now
        held = 0.0 if self._pressed_since is None else now - self._pressed_since
        self.last = {"dz": dz, "dxy": dxy, "still": still, "held_s": round(held, 1)}
        return self._pressed_since is not None and held >= p.hold_s


@dataclass
class LiftPlan:
    t0: float
    start: np.ndarray  # left wrist xyz at the trigger, arm_origin
    params: LiftParams

    def active(self, t: float) -> bool:
        return self.t0 <= t <= self.t0 + self.params.duration_s

    def target(self, t: float) -> np.ndarray:
        a = min(max((t - self.t0) / self.params.duration_s, 0.0), 1.0)
        return self.start + np.array([0.0, 0.0, self.params.height_m * a])

    def step_targets(self, t_obs: float, n: int, step_s: float) -> tuple[np.ndarray, np.ndarray]:
        """(weights (n,), targets (n, 3)) for chunk steps at t_obs + k * step_s."""
        times = t_obs + np.arange(n) * step_s
        weights = np.array([1.0 if self.active(t) else 0.0 for t in times])
        targets = np.stack([self.target(t) for t in times])
        return weights, targets


def lift_reward(fk: ArmFK, weights, targets, xy_weight: float):
    """R(actions): minus the mean squared distance (cm) of the left wrist from the
    plan's targets over the chunk steps in the window; actions (1, H, 16) unnormalized."""
    import torch

    def reward(actions):
        wrist = fk.torch_wrist("left", actions[0, :, 8:15])
        w = torch.as_tensor(weights, dtype=wrist.dtype, device=wrist.device)
        tgt = torch.as_tensor(targets, dtype=wrist.dtype, device=wrist.device)
        err = (wrist - tgt) / 0.01  # cm
        sq = err[:, 2] ** 2 + xy_weight * (err[:, 0] ** 2 + err[:, 1] ** 2)
        return -(w * sq).sum() / w.sum().clamp_min(1.0)

    return reward
