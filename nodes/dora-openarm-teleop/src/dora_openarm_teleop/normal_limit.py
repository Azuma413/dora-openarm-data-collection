"""Let an arm pressed against a surface slide when friction holds it (docs/teleop.md, Impedance).

The joint impedance pulls each joint toward its command with kp·(q* − q). Where the
fingertips touch something, those torques add up to a force there whose direction
is set by the arm's Jacobian, not by where the command is. On the robot the
policy's commands moved the right fingertips along a mannequin's back while the
springs pressed them into it with 12.6 N, about as hard as they pushed along it
(12.7 N): friction held the arm for 20 s.

Capping the press outright did not do: 3 N everywhere stopped the left arm 5 cm
short of the back (the cap also took its reach in free air), and 6 N in contact
let the left arm place the patch 9 cm off its target and the right arm press it
too lightly to stick. Pressing is part of the task.

So the press is only eased while the arm is stuck trying to slide: the fingertips
have not moved for ``still_s`` while the springs push them along the surface with
at least ``along_min`` N. Then the force into the surface (along ``normal``) is
let down from where it was by ``rate`` N/s, no lower than ``floor`` N, until the
fingertips move; once they move faster than ``move_speed`` the full press comes
back at once. A press with little push along the surface is never touched, nor is
anything in free air (the fingertips move there).

Every MIT command: the springs' force at the fingertip point is F = (J Jᵀ)⁻¹ J
τ_spring (position Jacobian at the measured joints); while easing, the part of its
normal component above the allowed force is removed with τ −= Jᵀ (excess · normal).
"""

from __future__ import annotations

import math
import time

import mujoco
import numpy as np

from dora_openarm_teleop import model_info
from dora_openarm_teleop.gravity import ARM_DOF

# Fingertip centre in the ee_control_point site frame: the far ends of the finger
# meshes, 16.8 cm out along the site's -z (as dora_openarm_policy.place).
FINGERTIP_LOCAL = (-0.0135, 0.0, -0.165)
# Into a mannequin's back as the pedestal robot sees it, arm_origin (x forward,
# y left, z up): the mean of the planes fitted to the head depth at 17 patch
# targets (configs/head_camera.json); the back curves, ~20 deg either way.
DEFAULT_NORMAL = (0.84, -0.067, -0.539)


class SlipRelease:
    """Torque to add to one arm's MIT command so friction does not hold it in place."""

    def __init__(
        self,
        side: str,
        normal=DEFAULT_NORMAL,
        scene: str = "demo",
        rate: float = 4.0,
        floor: float = 2.0,
        along_min: float = 3.0,
        still_speed: float = 0.01,
        still_s: float = 0.15,
        move_speed: float = 0.02,
        point_local=FINGERTIP_LOCAL,
        damping: float = 1e-4,
        clock=time.monotonic,
    ) -> None:
        n = np.asarray(normal, dtype=float)
        if n.shape != (3,) or not np.linalg.norm(n) > 0:
            raise ValueError("normal must be a nonzero 3-vector")
        if rate <= 0 or floor < 0 or along_min < 0:
            raise ValueError("rate must be positive, floor and along_min not negative")
        self.side = side
        self.normal = n / np.linalg.norm(n)
        self.rate, self.floor, self.along_min = float(rate), float(floor), float(along_min)
        self._still_speed, self._still_s, self._move_speed = still_speed, still_s, move_speed
        self._local = np.asarray(point_local, dtype=float)
        self._damping = damping
        self._clock = clock
        self._model = model_info.load_model(scene)
        self._data = mujoco.MjData(self._model)
        m = self._model
        joints = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"openarm_{side}_joint{j}") for j in range(1, ARM_DOF + 1)
        ]
        self._qadr = [int(m.jnt_qposadr[j]) for j in joints]
        self._dofs = [int(m.jnt_dofadr[j]) for j in joints]
        self._site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_ee_control_point")
        self._origin = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, model_info.ORIGIN_SITE)
        self._jac = np.zeros((3, m.nv))
        self._point = np.zeros(3)
        self._prev: tuple[float, np.ndarray] | None = None
        self._speed = 0.0  # m/s of the fingertip, smoothed
        self._still_since: float | None = None
        self._last_t: float | None = None
        self.allowed = math.inf  # N into the surface the springs may press; inf: not easing
        # For logging: (force into the surface, force along it, allowed) at the last command.
        self.last = (0.0, 0.0, math.inf)

    def jacobian(self, q7: np.ndarray) -> np.ndarray:
        """(3, 7) position Jacobian of the fingertip point in arm_origin at joints q7."""
        m, d = self._model, self._data
        d.qpos[:] = m.qpos0
        d.qpos[self._qadr] = np.asarray(q7, dtype=float)[:ARM_DOF]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        point = d.site_xpos[self._site] + d.site_xmat[self._site].reshape(3, 3) @ self._local
        mujoco.mj_jac(m, d, self._jac, None, point, m.site_bodyid[self._site])
        rot = d.site_xmat[self._origin].reshape(3, 3)
        self._point = (point - d.site_xpos[self._origin]) @ rot
        return rot.T @ self._jac[:, self._dofs]

    @property
    def easing(self) -> bool:
        return math.isfinite(self.allowed)

    def torque(self, q_cmd: np.ndarray, q_meas: np.ndarray, kp: np.ndarray) -> np.ndarray:
        """Nm to add to joints 1-7 (zeros unless the arm is stuck pressing while pushed along)."""
        now = self._clock()
        dt = 0.0 if self._last_t is None else min(max(now - self._last_t, 0.0), 0.1)
        self._last_t = now
        q_cmd = np.asarray(q_cmd, dtype=float)[:ARM_DOF]
        q_meas = np.asarray(q_meas, dtype=float)[:ARM_DOF]
        spring = np.asarray(kp, dtype=float)[:ARM_DOF] * (q_cmd - q_meas)
        jac = self.jacobian(q_meas)
        force = np.linalg.solve(jac @ jac.T + self._damping * np.eye(3), jac @ spring)
        into = float(force @ self.normal)
        along = float(np.linalg.norm(force - into * self.normal))
        self._track_speed(now)

        stuck_trying = self._speed < self._still_speed and along >= self.along_min and into > self.floor
        if stuck_trying:
            self._still_since = now if self._still_since is None else self._still_since
        else:
            self._still_since = None
        if self._speed > self._move_speed:
            self.allowed = math.inf  # sliding (or free): the full press again
        elif self._still_since is not None and now - self._still_since >= self._still_s:
            start = into if not self.easing else self.allowed
            self.allowed = max(self.floor, min(start, into) - self.rate * dt)
        self.last = (into, along, self.allowed)
        excess = into - self.allowed
        if not self.easing or excess <= 0.0:
            return np.zeros(ARM_DOF)
        return -jac.T @ (excess * self.normal)

    def _track_speed(self, now: float) -> None:
        if self._prev is not None and 1e-4 < now - self._prev[0] < 0.5:
            speed = float(np.linalg.norm(self._point - self._prev[1])) / (now - self._prev[0])
            # About 40 ms of smoothing at the 250 Hz commands.
            self._speed += min(1.0, (now - self._prev[0]) / 0.04) * (speed - self._speed)
        self._prev = (now, self._point.copy())
