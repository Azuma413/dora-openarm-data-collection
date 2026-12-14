"""Classical control of the left arm at the back, on top of the policy (no torch).

* ``PressControl`` -- pressing the patch on. Run 20261214-224028: the policy, steered
  at 2.5 cm past the back, commanded the fingertips only 0.4 cm past it and they
  stopped 0.1 cm short (about 2 N at the arm's ~340 N/m along the back's normal):
  the left hand never pressed. Once the fingertips are in front of the target, the
  left arm's joint targets are shifted along the normal into the back (a pure
  translation, by inverse kinematics) until the gate's command is ``gap_m`` past the
  measured fingertips: the joint impedance then pushes with stiffness x gap. The
  depth is regulated on that gap, so it presses the same whether the back is a
  centimetre nearer or farther than the head camera's depth said.
* contact -- the fingertips are blocked by the back: the gap is open and they are
  still. In free air the gap stays at 0.1-0.4 cm (gravity, tracking), so a hand
  hovering in front of the back is not taken as touching.
* ``FailureDetector`` -- before the right hand presses: the left fingertips stopped
  on the back far from the target, or stalled away from it.
* ``translate_ik`` / ``retreat_target`` -- moving the left fingertips off the back
  along its normal (intervention and recovery), keeping the hand's orientation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dora_openarm_policy.place import FINGERTIP_LOCAL, PlaceTarget

# Points of the left hand moved together: a translation of all three keeps the
# orientation (the fingertips, the wrist site, a point 5 cm across).
HAND_POINTS = np.array([FINGERTIP_LOCAL, [0.0, 0.0, 0.0], [0.0, 0.05, 0.0]])
LEFT = slice(8, 15)


def translate_step(fk, q16: np.ndarray, side: str, shift: np.ndarray, damping: float = 0.01) -> np.ndarray:
    """Joint change (7,) that translates the side's hand by ``shift`` (m), to first
    order: damped least squares on the three hand points."""
    _, jac = fk.points_jacobian(q16, side, HAND_POINTS)
    goal = np.tile(np.asarray(shift, float), len(HAND_POINTS))
    jt = jac.T
    return jt @ np.linalg.solve(jac @ jt + damping**2 * np.eye(jac.shape[0]), goal)


def translate_ik(
    fk,
    q16: np.ndarray,
    side: str,
    shift: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
    iters: int = 20,
    tol_m: float = 5e-4,
) -> tuple[np.ndarray, float]:
    """q16 with the side's hand translated by ``shift`` (m), within [lower, upper] for
    its 7 joints, and the fingertips' remaining error (m)."""
    q = np.asarray(q16, np.float64).copy()
    sl = slice(0, 7) if side == "right" else LEFT
    goal = fk.points(q, side, HAND_POINTS) + np.asarray(shift, float)
    err = 0.0
    for _ in range(iters):
        now = fk.points(q, side, HAND_POINTS)
        err = float(np.linalg.norm(goal[0] - now[0]))
        if np.max(np.linalg.norm(goal - now, axis=1)) <= tol_m:
            break
        # Whole remaining error at once: the hand points are near-linear over ~10 cm.
        dq = translate_step(fk, q, side, (goal - now).mean(axis=0))
        q[sl] += dq
        if lower is not None and upper is not None:
            q[sl] = np.clip(q[sl], lower, upper)
    err = float(np.linalg.norm(goal[0] - fk.points(q, side, HAND_POINTS)[0]))
    return q, err


@dataclass(frozen=True)
class PressParams:
    # Start pressing once the measured fingertips are this close to the target along
    # the back and this close to its plane. On the robot the placement steering left
    # them 3.1-3.8 cm from the target where the patch went on, 6+ cm where it failed.
    start_along_m: float = 0.05
    start_out_m: float = 0.04
    # The gate's command this far past the measured fingertips, along the normal:
    # ~5 N at ~340 N/m (left arm, default IMPEDANCE_KP, at the back).
    gap_m: float = 0.015
    stiffness_n_per_m: float = 340.0  # for the log only
    gain: float = 4.0  # 1/s: depth rate per metre of gap error
    rate_mps: float = 0.03  # deepest change of the depth per second
    max_depth_m: float = 0.06
    release_mps: float = 0.1
    # Blocked by the back: the gap at least this, the wrist still.
    contact_gap_m: float = 0.008
    still_speed: float = 0.02  # m/s
    still_s: float = 0.3


@dataclass
class PressControl:
    """The left arm's press into the back, as a depth (m) along the normal added to
    the policy's joint targets."""

    params: PressParams = field(default_factory=PressParams)
    engaged: bool = False
    releasing: bool = False
    depth: float = 0.0
    gap: float = 0.0
    blocked: bool = False
    normal: np.ndarray | None = None  # into the robot (the PlaceTarget's normal)
    _t: float | None = None
    _hist: list = field(default_factory=list)
    _jac_q: np.ndarray | None = None
    _jac_t: float = -1.0
    _step: np.ndarray | None = None  # joint change per metre of depth

    def reset(self) -> None:
        self.engaged = self.releasing = self.blocked = False
        self.depth = self.gap = 0.0
        self.normal = None
        self._t = None
        self._hist = []
        self._step = None
        self._jac_q = None

    def release(self) -> None:
        """Ease the depth back to zero (the lift, a retreat)."""
        if self.engaged:
            self.releasing = True

    def update(self, now: float, target: PlaceTarget, tip_meas: np.ndarray, tip_cmd: np.ndarray | None,
               wrist: np.ndarray, allow: bool) -> bool:
        """At up to 50 Hz while running. Returns whether the fingertips are blocked by the back."""
        p = self.params
        dt = 0.0 if self._t is None else min(max(now - self._t, 0.0), 0.1)
        self._t = now
        along, out = target.distances(tip_meas)
        if not self.engaged and allow and along <= p.start_along_m and out <= p.start_out_m:
            self.engaged = True
            self.normal = np.asarray(target.normal, float).copy()
        self._hist.append((now, np.asarray(wrist, float)))
        self._hist = [h for h in self._hist if now - h[0] <= p.still_s + 0.2]
        old = next((h for h in self._hist if now - h[0] <= p.still_s), None)
        span = now - old[0] if old else 0.0
        moved = max(float(np.linalg.norm(h[1] - old[1])) for h in self._hist if h[0] >= old[0]) if old else 0.0
        still = span >= p.still_s * 0.9 and moved <= p.still_speed * span
        # Positive: the command is past the measured fingertips, into the back.
        self.gap = 0.0 if tip_cmd is None else float((tip_meas - tip_cmd) @ target.normal)
        if self.releasing:
            self.depth = max(0.0, self.depth - p.release_mps * dt)
            if self.depth == 0.0:
                self.engaged = self.releasing = False
        elif self.engaged:
            rate = float(np.clip(p.gain * (p.gap_m - self.gap), -p.rate_mps, p.rate_mps))
            self.depth = float(np.clip(self.depth + rate * dt, 0.0, p.max_depth_m))
        self.blocked = self.engaged and not self.releasing and still and self.gap >= p.contact_gap_m
        return self.blocked

    def apply(self, fk, q16: np.ndarray, now: float) -> np.ndarray:
        """The policy's joint targets with the press added (the left arm only)."""
        if self.depth <= 0.0 or self.normal is None:
            return q16
        q16 = np.asarray(q16, np.float64)
        # The joint change per metre into the back, refreshed every 50 ms or when the
        # policy's target has moved (it is a first-order step, good over a few cm).
        if (
            self._step is None
            or now - self._jac_t > 0.05
            or self._jac_q is None
            or np.max(np.abs(self._jac_q - q16[LEFT])) > 0.05
        ):
            self._step = translate_step(fk, q16, "left", -self.normal)
            self._jac_q = q16[LEFT].copy()
            self._jac_t = now
        out = q16.copy()
        out[LEFT] += self._step * self.depth
        return out

    def status(self) -> dict:
        p = self.params
        return {
            "engaged": self.engaged,
            "releasing": self.releasing,
            "depth_cm": round(self.depth * 100, 1),
            "gap_cm": round(self.gap * 100, 2),
            "force_n": round(max(self.gap, 0.0) * p.stiffness_n_per_m, 1),
            "blocked": self.blocked,
        }


@dataclass(frozen=True)
class FailureParams:
    # Stopped on the back this far from the target along it: the patch goes on in the
    # wrong place. Where it went on right: 3.1-3.8 cm; wrong: 6.0 cm (and 6-15 cm stalls).
    miss_m: float = 0.05
    near_m: float = 0.015  # "on the back": the fingertips this close to its plane
    still_s: float = 1.0
    still_move_m: float = 0.007
    # Stalled: the left wrist moved less than this over stall_s, away from the target.
    stall_s: float = 4.0
    stall_move_m: float = 0.015
    # Not a stall when this close to the target (the press takes it from there; run
    # 20261214-224028 waited 4 s at 3.6 cm / +0.1 cm for the right hand, then went on).
    stall_ok_out_m: float = 0.04
    grace_s: float = 2.0  # after Start, before anything counts


class FailureDetector:
    """Before the right hand presses: has the placement failed? (None, or why)"""

    def __init__(self, params: FailureParams | None = None) -> None:
        self.params = params or FailureParams()
        self._hist: list[tuple[float, np.ndarray]] = []
        self.last: dict = {}

    def reset(self) -> None:
        self._hist.clear()
        self.last = {}

    @staticmethod
    def _moved(hist, now: float, window: float) -> float | None:
        old = [h for h in hist if now - h[0] <= window]
        if not old or now - old[0][0] < window * 0.9:
            return None
        ref = old[-1][1]
        return max(float(np.linalg.norm(h[1] - ref)) for h in old)

    def update(self, now: float, since_start: float, tip: np.ndarray, wrist: np.ndarray, target: PlaceTarget,
               contact: bool, pressing: bool) -> str | None:
        p = self.params
        self._hist.append((now, np.asarray(wrist, float)))
        self._hist = [h for h in self._hist if now - h[0] <= p.stall_s + 0.5]
        along, out = target.distances(tip)
        self.last = {"along_cm": round(along * 100, 1), "out_cm": round(out * 100, 1)}
        if since_start < p.grace_s:
            return None
        on_back = contact or out <= p.near_m
        moved = self._moved(self._hist, now, p.still_s)
        if on_back and along > p.miss_m and moved is not None and moved <= p.still_move_m:
            return f"stopped on the back {along * 100:.1f} cm from the target"
        if contact or pressing or (along <= p.miss_m and out <= p.stall_ok_out_m):
            return None  # on the target, being pressed there, or in front of it
        moved = self._moved(self._hist, now, p.stall_s)
        if moved is not None and moved <= p.stall_move_m:
            return f"stalled {along * 100:.1f} cm from the target along the back, {out * 100:.1f} cm off it"
        return None


def retreat_target(
    fk,
    q16: np.ndarray,
    normal: np.ndarray,
    out_now: float,
    retreat_m: float,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """q16 with the left fingertips moved along ``normal`` (out of the back) until they
    are ``retreat_m`` off its plane (no move if they already are). Returns
    (q16, how far they move (m), the IK's remaining error (m))."""
    move = max(0.0, retreat_m - out_now)
    if move <= 0.0:
        return np.asarray(q16, np.float64).copy(), 0.0, 0.0
    q, err = translate_ik(fk, q16, "left", np.asarray(normal, float) * move, lower, upper)
    return q, move, err
