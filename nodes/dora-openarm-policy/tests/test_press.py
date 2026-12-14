import numpy as np
import pytest

from dora_openarm_policy.controller import RETREATED, RETREATING, RUNNING, STOPPED, Controller
from dora_openarm_policy.lift import ArmFK
from dora_openarm_policy.place import FINGERTIP_LOCAL, PlaceTarget
from dora_openarm_policy.press import (
    HAND_POINTS,
    FailureDetector,
    PressControl,
    PressParams,
    retreat_target,
    translate_ik,
)

# The commanded pose 6 s into run 20261214-224028: the left fingertips 1 cm in front of
# the back, 3 cm from the target.
Q_APPROACH = np.array([-0.4662, -0.0024, -0.012, 1.9187, -0.0225, -0.1046, -0.0138, -0.4712,
                       -0.5305, 0.108, 0.3667, 1.4544, -1.4643, 0.3306, 1.049, 0.0])
NORMAL = np.array([-0.86, 0.02, 0.51]) / np.linalg.norm([-0.86, 0.02, 0.51])


@pytest.fixture(scope="module")
def fk():
    return ArmFK()


def target_at(point, normal=NORMAL):
    return PlaceTarget(np.asarray(point, float), np.asarray(normal, float), np.zeros(3), (0, 0, 1, 1))


def test_the_retreat_translates_the_left_hand_off_the_back_and_keeps_its_orientation(fk):
    before = fk.points(Q_APPROACH, "left", HAND_POINTS)
    q, move, err = retreat_target(fk, Q_APPROACH, NORMAL, out_now=0.01, retreat_m=0.08)
    after = fk.points(q, "left", HAND_POINTS)
    assert move == pytest.approx(0.07)
    # Every hand point moved by the same 7 cm along the normal: a translation.
    np.testing.assert_allclose(after - before, np.tile(NORMAL * 0.07, (3, 1)), atol=0.004)
    assert err < 0.004
    np.testing.assert_array_equal(q[:8], Q_APPROACH[:8])  # the right arm is not touched


def test_no_retreat_when_already_that_far_off_the_back(fk):
    q, move, _ = retreat_target(fk, Q_APPROACH, NORMAL, out_now=0.10, retreat_m=0.08)
    assert move == 0.0
    np.testing.assert_array_equal(q, Q_APPROACH)


def test_the_retreat_stays_inside_the_joint_limits(fk):
    lower = Q_APPROACH[8:15] - 0.05
    upper = Q_APPROACH[8:15] + 0.05
    q, err = translate_ik(fk, Q_APPROACH, "left", NORMAL * 0.08, lower, upper)
    assert np.all(q[8:15] >= lower - 1e-12) and np.all(q[8:15] <= upper + 1e-12)
    assert err > 0.01  # it says it could not get there


class Contact:
    """The left fingertips as the impedance would leave them: where the gate's command
    puts them, sagging 2 mm in free air, and held at the back's plane (``back_out`` off
    the target's plane) when the command is past it."""

    def __init__(self, fk, target, back_out=0.0):
        self.fk, self.target, self.back_out = fk, target, back_out

    def measured(self, q_cmd):
        tip_cmd = self.fk.point(q_cmd, "left", FINGERTIP_LOCAL)
        n = self.target.normal
        tip = tip_cmd + 0.002 * n
        _, out = self.target.distances(tip)
        if out < self.back_out:
            tip = tip + (self.back_out - out) * n
        return tip, tip_cmd


def run_press(fk, back_out, policy_out, seconds=4.0, hz=50.0):
    """Closed loop: the policy holds the fingertips ``policy_out`` off the target's plane;
    the press adds its depth; the back is at ``back_out``."""
    tip0 = fk.point(Q_APPROACH, "left", FINGERTIP_LOCAL)
    # The target 3 cm along the back from the fingertips, its plane policy_out behind them.
    side = np.cross(NORMAL, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    target = target_at(tip0 - policy_out * NORMAL + 0.03 * side)
    world = Contact(fk, target, back_out)
    press = PressControl(PressParams())
    trace = []
    for k in range(int(seconds * hz)):
        now = k / hz
        q_cmd = press.apply(fk, Q_APPROACH, now)
        tip, tip_cmd = world.measured(q_cmd)
        wrist = tip  # still unless the depth moves it
        blocked = press.update(now, target, tip, tip_cmd, wrist, allow=True)
        trace.append((now, press.depth, press.gap, blocked, target.distances(tip)[1]))
    return press, trace


def test_the_press_pushes_a_hovering_hand_onto_the_back_and_holds_the_gap(fk):
    # Run 20261214-224028: the policy left the fingertips 1 cm short of the back.
    press, trace = run_press(fk, back_out=0.0, policy_out=0.01)
    assert press.engaged
    first_blocked = next(t for t, _, _, b, _ in trace if b)
    assert first_blocked < 1.5
    _, depth, gap, blocked, out = trace[-1]
    assert blocked and gap == pytest.approx(PressParams().gap_m, abs=0.002)
    assert out == pytest.approx(0.0, abs=1e-3)  # on the back, not through it
    # 1 cm to the back + the gap - the sag, and a little more: the press's joint step
    # is first order (~94 % of the depth reaches the fingertips); the gap loop makes up for it.
    assert 0.023 <= depth <= 0.03


def test_the_press_finds_a_back_farther_than_the_depth_said(fk):
    # The head camera is good to ~1.5 cm: the back 2 cm behind the plane it gave.
    _, trace = run_press(fk, back_out=-0.02, policy_out=0.01, seconds=6.0)
    _, depth, _, blocked, out = trace[-1]
    assert blocked and out == pytest.approx(-0.02, abs=1e-3)
    assert depth > 0.04


def test_a_hand_in_free_air_is_not_taken_as_touching(fk):
    press, trace = run_press(fk, back_out=-1.0, policy_out=0.01, seconds=1.0)
    assert not any(b for *_, b, _ in trace)
    assert press.gap < PressParams().contact_gap_m


def test_the_press_waits_until_the_fingertips_are_in_front_of_the_target(fk):
    tip = fk.point(Q_APPROACH, "left", FINGERTIP_LOCAL)
    press = PressControl(PressParams())
    press.update(0.0, target_at(tip - 0.10 * NORMAL), tip, tip, tip, allow=True)  # 10 cm off the back
    assert not press.engaged
    press.update(0.02, target_at(tip - 0.01 * NORMAL), tip, tip, tip, allow=False)  # not allowed
    assert not press.engaged
    press.update(0.04, target_at(tip - 0.01 * NORMAL), tip, tip, tip, allow=True)
    assert press.engaged


def test_the_release_eases_the_depth_back_to_zero(fk):
    press, _ = run_press(fk, back_out=0.0, policy_out=0.01, seconds=3.0)
    depth = press.depth
    press.release()
    tip = fk.point(Q_APPROACH, "left", FINGERTIP_LOCAL)
    target = target_at(tip)
    for k in range(1, 10):
        press.update(3.0 + k * 0.02, target, tip, tip, tip, allow=False)  # lifting: not again
    assert press.depth == pytest.approx(depth - 0.1 * (0.04 + 8 * 0.02), abs=1e-4)
    for k in range(10, 60):
        press.update(3.0 + k * 0.02, target, tip, tip, tip, allow=False)
    assert press.depth == 0.0 and not press.engaged
    np.testing.assert_array_equal(press.apply(fk, Q_APPROACH, 4.0), Q_APPROACH)


def feed(detector, target, path, start=0.0, hz=50.0, contact=False, pressing=False):
    """path(t) -> fingertip; returns the first failure and when."""
    for k in range(int(10 * hz)):
        t = start + k / hz
        tip = path(t)
        why = detector.update(t, t, tip, tip, target, contact=contact, pressing=pressing)
        if why:
            return t, why
    return None


def test_stopping_on_the_back_far_from_the_target_is_a_failure():
    target = target_at([0.4, 0.0, -0.2])
    side = np.cross(NORMAL, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    hit = feed(FailureDetector(), target, lambda t: target.point + 0.065 * side + 0.005 * NORMAL)
    assert hit is not None and "6.5 cm" in hit[1] and hit[0] < 3.5


def test_stopping_on_the_target_or_in_front_of_it_is_not():
    target = target_at([0.4, 0.0, -0.2])
    side = np.cross(NORMAL, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    assert feed(FailureDetector(), target, lambda t: target.point + 0.035 * side, contact=True) is None
    assert feed(FailureDetector(), target, lambda t: target.point + 0.035 * side + 0.02 * NORMAL) is None


def test_a_hand_stalled_away_from_the_target_is_a_failure_but_not_one_on_its_way():
    target = target_at([0.4, 0.0, -0.2])
    hit = feed(FailureDetector(), target, lambda t: target.point + 0.12 * NORMAL)
    assert hit is not None and "stalled" in hit[1] and 3.5 <= hit[0] <= 4.1
    moving = lambda t: target.point + (0.20 - 0.015 * t) * NORMAL  # 1.5 cm/s
    assert feed(FailureDetector(), target, moving) is None


def test_the_controller_retreats_then_holds_as_retreated():
    ctl = Controller()
    here = np.zeros(16)
    for side, sl in (("right", slice(0, 8)), ("left", slice(8, 16))):
        ctl.on_cmd(side, here[sl])
    assert ctl.start(0.0) is None
    goal = here.copy()
    goal[8] = 0.3  # 0.3 rad: 1 s at 0.3 rad/s
    goal[7] = 0.5  # a gripper: left as it is
    assert ctl.retreat(0.0, goal, "test") is None
    assert ctl.mode == RETREATING
    mid = ctl.step(0.5)
    assert 0.0 < mid["left"][0] < 0.3 and mid["right"][7] == 0.0
    end = ctl.step(1.01)
    assert end["left"][0] == pytest.approx(0.3)
    assert ctl.mode == STOPPED and ctl.reason == RETREATED
    assert ctl.step(2.0)["left"][0] == pytest.approx(0.3)
    assert ctl.start(2.0) is None and ctl.mode == RUNNING


def test_the_running_targets_go_through_the_adjust_hook():
    ctl = Controller()
    for side in ("right", "left"):
        ctl.on_cmd(side, np.zeros(8))
    ctl.adjust = lambda q, now: q + 1.0
    ctl.start(0.0)
    out = ctl.step(0.1)
    assert out["left"][0] == 1.0
