import math

import numpy as np
import pytest

from dora_openarm_teleop.normal_limit import DEFAULT_NORMAL, SlipRelease

KP = np.array([20, 20, 12, 12, 10, 10, 10.0])
Q = np.array([0.3, 0.1, 0.0, 1.2, 0.0, 0.2, 0.0])  # an arm reaching forward


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def force(rel, tau, q):
    jac = rel.jacobian(q)
    return np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(3), jac @ tau)


def command_pushing(rel, q, into, along=0.0):
    """Joint command whose springs push `into` N along the normal and `along` N across it."""
    n = rel.normal
    side = np.cross(n, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    jac = rel.jacobian(q)
    return q + np.linalg.lstsq(np.diag(KP), jac.T @ (into * n + along * side), rcond=None)[0]


def run(rel, clock, q_cmd, q, seconds):
    tau = np.zeros(7)
    for _ in range(int(seconds / 0.004)):
        tau = rel.torque(q_cmd, q, KP)
        clock.t += 0.004
    return tau


@pytest.mark.parametrize("side", ["right", "left"])
def test_stuck_while_pushed_along_the_press_is_let_down_to_the_floor(side):
    clock = Clock()
    rel = SlipRelease(side, rate=4.0, floor=2.0, clock=clock)
    q_cmd = command_pushing(rel, Q, 12.0, 12.0)  # the stall on the robot: 12.6 N in, 12.7 along
    run(rel, clock, q_cmd, Q, 0.1)
    assert not rel.easing  # not yet: still for less than still_s
    tau = run(rel, clock, q_cmd, Q, 1.15)  # still from 0 s, easing from 0.15 s: 1.1 s at 4 N/s
    assert rel.allowed == pytest.approx(12.0 - 4.0 * 1.1, abs=0.2)
    n = rel.normal
    spring = KP * (q_cmd - Q)
    after = force(rel, spring + tau, Q)
    assert after @ n == pytest.approx(rel.allowed, abs=0.1)
    before = force(rel, spring, Q)
    assert after - (after @ n) * n == pytest.approx(before - (before @ n) * n, abs=0.05)  # along: untouched
    run(rel, clock, q_cmd, Q, 5.0)
    assert rel.allowed == pytest.approx(2.0)  # the floor


def test_once_it_slides_the_full_press_comes_back():
    clock = Clock()
    rel = SlipRelease("right", clock=clock)
    q_cmd = command_pushing(rel, Q, 12.0, 12.0)
    run(rel, clock, q_cmd, Q, 1.0)
    assert rel.easing
    jac = rel.jacobian(Q)
    step = np.linalg.lstsq(jac, 0.0002 * np.cross(rel.normal, [0, 0, 1.0]), rcond=None)[0]  # 5 cm/s along
    q = Q.copy()
    for _ in range(50):
        rel.torque(q_cmd, q, KP)
        q = q + step
        clock.t += 0.004
    assert not rel.easing and math.isinf(rel.allowed)


def test_a_press_without_a_push_along_is_never_eased():
    clock = Clock()
    rel = SlipRelease("right", clock=clock)
    tau = run(rel, clock, command_pushing(rel, Q, 12.0, 1.0), Q, 2.0)
    assert not rel.easing and np.allclose(tau, 0.0)


def test_reaching_through_free_air_is_never_eased():
    clock = Clock()
    rel = SlipRelease("left", clock=clock)
    jac = rel.jacobian(Q)
    step = np.linalg.lstsq(jac, 0.0002 * rel.normal, rcond=None)[0]  # 5 cm/s toward the surface
    q = Q.copy()
    for _ in range(250):
        tau = rel.torque(command_pushing(rel, q, 8.0, 6.0), q, KP)
        assert not rel.easing and np.allclose(tau, 0.0)
        q = q + step
        clock.t += 0.004


def test_the_default_normal_points_forward_and_down():
    n = np.asarray(DEFAULT_NORMAL)
    assert n[0] > 0.7 and n[2] < -0.4
