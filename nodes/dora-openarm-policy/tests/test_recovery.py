"""Intervention (a new bbox mid-run) and recovery: retreat the left hand, run again."""

import time

import numpy as np
import pyarrow as pa
import pytest
from test_node import FakePolicy, ev, feed_world, jpeg, state
from test_press import NORMAL, Q_APPROACH

from dora_openarm_policy.controller import PASSTHROUGH, RETREATING, RUNNING, STOPPED
from dora_openarm_policy.lift import ArmFK
from dora_openarm_policy.main import qpos_array
from dora_openarm_policy.place import FINGERTIP_LOCAL

BBOX_A = [0.40, 0.55, 0.50, 0.70]
BBOX_B = [0.45, 0.50, 0.55, 0.65]


class SteerablePolicy(FakePolicy):
    supports_steering = True


@pytest.fixture
def node():
    from test_node import node as make_node

    return make_node.__wrapped__()


@pytest.fixture(scope="module")
def fk():
    return ArmFK()


@pytest.fixture
def clock(monkeypatch):
    t = [time.monotonic()]
    monkeypatch.setattr(time, "monotonic", lambda: t[0])
    return t


def at_the_back(n, fk, clock):
    """The robot at the recorded approach pose, the policy started on BBOX_A."""
    n.policy = SteerablePolicy()
    n.fk = fk
    lines = []
    n.log = lines.append
    n.lines = lines
    feed_world(n)
    world(n, Q_APPROACH)
    n.bbox = list(BBOX_A)
    n.shared.requests.put(("action", "start"))
    tick(n, clock)
    assert n.ctl.mode == RUNNING and n._episode
    chunk = np.tile(Q_APPROACH, (30, 1))
    n.results.put(("chunk", chunk, clock[0], n.ctl.run_id, {"latency_ms": 1}))
    tick(n, clock)
    return n


def world(n, q16):
    for side, sl in (("right", slice(0, 8)), ("left", slice(8, 16))):
        n.on_event(ev(f"state_{side}", state(q16[sl]), start_epoch=1))
        n.on_event(ev(f"cmd_{side}", qpos_array(q16[sl])))
        n.on_event(ev(f"ik_{side}", qpos_array(q16[sl])))


HEAD = jpeg(np.zeros((720, 1280, 3), np.uint8))
WRIST = jpeg(np.zeros((600, 960, 3), np.uint8))


def tick(n, clock, dt=0.02):
    clock[0] += dt
    n.on_event(ev("camera_head_left", HEAD, encoding="jpeg", width=1280, height=720))
    n.on_event(ev("camera_wrist_right", WRIST, encoding="jpeg", width=960, height=600))
    n.on_event(ev("tick", pa.array([0])))


def follow(n, clock, seconds):
    """Ticks with the arms following the commands exactly."""
    for _ in range(int(seconds / 0.02)):
        last = n.ctl._last
        if last is not None and n.ctl.mode != PASSTHROUGH:
            world(n, last)
        tick(n, clock)


def test_a_new_bbox_mid_run_retreats_the_left_hand_and_runs_again(node, fk, clock):
    n = at_the_back(node, fk, clock)
    run = n.ctl.run_id
    tip0 = fk.point(Q_APPROACH, "left", FINGERTIP_LOCAL)
    n.shared.requests.put(("bbox", list(BBOX_B)))
    tick(n, clock)
    assert n.ctl.mode == RETREATING and n.bbox == BBOX_B
    assert any("intervention" in line and "retreat" in line for line in n.lines), n.lines
    follow(n, clock, 3.0)
    # Retreated 8 cm along the back's normal (no target yet: the default normal), then
    # the policy again, a new run.
    assert n.ctl.mode == RUNNING and n.ctl.run_id > run + 1
    held = fk.point(n.ctl._hold, "left", FINGERTIP_LOCAL)
    np.testing.assert_allclose(held - tip0, NORMAL * 0.08, atol=0.006)
    assert n._recoveries == 0  # an intervention is not a retry


def test_no_bbox_change_once_the_right_hand_holds_the_patch(node, fk, clock):
    n = at_the_back(node, fk, clock)
    n._episode_pressed = True
    n.shared.requests.put(("bbox", list(BBOX_B)))
    follow(n, clock, 0.2)
    assert n.bbox == BBOX_A and n.ctl.mode == RUNNING
    assert any("refused" in line for line in n.lines)
    assert n.shared.status["recovery"]["intervention_open"] is False


def test_a_voice_stops_the_robot_and_the_new_bbox_restarts_it_from_off_the_back(node, fk, clock):
    n = at_the_back(node, fk, clock)
    n.shared.requests.put(("action", "voice_stop"))
    tick(n, clock)
    assert n.ctl.mode == STOPPED and n.ctl.reason == "voice"
    follow(n, clock, 1.0)
    assert n.ctl.mode == STOPPED  # held while the voice is understood
    run = n.ctl.run_id
    n.shared.requests.put(("bbox", list(BBOX_B)))
    tick(n, clock)
    assert n.ctl.mode == RETREATING and n.bbox == BBOX_B
    follow(n, clock, 3.0)
    assert n.ctl.mode == RUNNING
    # The voice's Start after its reply does not restart the run again.
    restarted = n.ctl.run_id
    n.shared.requests.put(("action", "start"))
    tick(n, clock)
    assert n.ctl.mode == RUNNING and n.ctl.run_id == restarted > run


def test_a_voice_stop_during_the_retreat_holds(node, fk, clock):
    n = at_the_back(node, fk, clock)
    n.shared.requests.put(("bbox", list(BBOX_B)))
    tick(n, clock)
    n.shared.requests.put(("action", "voice_stop"))
    tick(n, clock)
    follow(n, clock, 3.0)
    assert n.ctl.mode == STOPPED and n.ctl.reason == "voice"


def test_a_bbox_changed_while_stopped_from_the_ui_retreats_on_start(node, fk, clock):
    n = at_the_back(node, fk, clock)
    n.shared.requests.put(("action", "stop"))
    tick(n, clock)
    assert n.ctl.mode == STOPPED
    n.shared.requests.put(("bbox", list(BBOX_B)))
    tick(n, clock)
    assert n.ctl.mode == STOPPED and n.bbox == BBOX_B  # nothing moves while stopped
    assert n._why_not_start(clock[0]) is None
    n.shared.requests.put(("action", "start"))
    tick(n, clock)
    assert n.ctl.mode == RETREATING
    # Another Start while retreating (the voice's, after its reply) just waits for it.
    n.shared.requests.put(("action", "start"))
    tick(n, clock)
    assert n.ctl.mode == RETREATING
    follow(n, clock, 3.0)
    assert n.ctl.mode == RUNNING


def test_stop_during_the_retreat_holds_and_does_not_restart(node, fk, clock):
    n = at_the_back(node, fk, clock)
    n.shared.requests.put(("bbox", list(BBOX_B)))
    tick(n, clock)
    n.shared.requests.put(("action", "stop"))
    tick(n, clock)
    follow(n, clock, 3.0)
    assert n.ctl.mode == STOPPED and n.ctl.reason == "UI"


def test_failures_are_retried_then_the_episode_ends_as_one(node, fk, clock):
    n = at_the_back(node, fk, clock)
    for attempt in (1, 2):
        n._recover(clock[0], "test failure")
        assert n.ctl.mode == RETREATING and n._recoveries == attempt
        follow(n, clock, 3.0)
        assert n.ctl.mode == RUNNING
        n.results.put(("chunk", np.tile(n.ctl._hold, (30, 1)), clock[0], n.ctl.run_id, {"latency_ms": 1}))
        tick(n, clock)
    n._recover(clock[0], "test failure")
    assert n.ctl.mode == "returning" and n.ctl.after_return == "fail"
    follow(n, clock, 10.0)
    assert n.ctl.mode == PASSTHROUGH and not n._episode
    sent = [v[0].as_py() for o, v in n.sent if o == "clutch_control"]
    assert sent[-1] == "fail"


def test_the_right_arm_goes_back_to_the_episodes_start_if_it_moved(node, fk, clock):
    n = at_the_back(node, fk, clock)
    moved = Q_APPROACH.copy()
    moved[1] += 0.4  # the right shoulder: the wrist ~10 cm away
    world(n, moved)
    n.ctl._last = moved.copy()
    n._begin_retreat(clock[0], "test", restart=False)
    np.testing.assert_allclose(n.ctl._ret_to[:7], Q_APPROACH[:7])
    follow(n, clock, 4.0)
    assert n.ctl.mode == STOPPED


def test_the_node_presses_the_left_hand_until_the_back_blocks_it(node, fk, clock):
    """The policy holds the fingertips 1 cm in front of the target; the back is there."""
    from dora_openarm_policy.place import PlaceTarget

    n = at_the_back(node, fk, clock)
    tip = fk.point(Q_APPROACH, "left", FINGERTIP_LOCAL)
    bbox_px = tuple(float(v) for v in n._bbox_px(n.bbox))
    n.place_target = PlaceTarget(tip - 0.01 * NORMAL, NORMAL.copy(), np.zeros(3), bbox_px)
    n._run_started -= 5.0
    for _ in range(int(3.0 / 0.02)):
        command = n.ctl._last.copy()
        # The fingertips follow the command until the back (1 cm in) stops them.
        tip_cmd = fk.point(command, "left", FINGERTIP_LOCAL)
        depth_past = float((tip - 0.01 * NORMAL - tip_cmd) @ NORMAL)
        measured = command.copy()
        if depth_past > 0:  # held at the back: the press's joint step undone by that much
            measured[8:15] -= n.press_ctl._step * depth_past
        for side, sl in (("right", slice(0, 8)), ("left", slice(8, 16))):
            n.on_event(ev(f"state_{side}", state(measured[sl]), start_epoch=1))
            n.on_event(ev(f"cmd_{side}", qpos_array(command[sl])))
        n.results.put(("chunk", np.tile(Q_APPROACH, (30, 1)), clock[0], n.ctl.run_id, {"latency_ms": 1}))
        tick(n, clock)
    status = n.press_ctl.status()
    assert status["engaged"] and status["blocked"], status
    assert status["gap_cm"] == pytest.approx(1.5, abs=0.3)
    assert n.contact_at is not None
    assert any("pressed" in line and "N)" in line for line in n.lines), n.lines[-5:]
    # The command went past the back by the gap: the left joints moved off the policy's.
    assert np.max(np.abs(n.ctl._last[8:15] - Q_APPROACH[8:15])) > 0.02
