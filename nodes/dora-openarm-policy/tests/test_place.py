import numpy as np
import pytest
import torch

from dora_openarm_policy.lift import ArmFK
from dora_openarm_policy.place import (
    FINGERTIP_LOCAL,
    ContactDetector,
    HeadCamera,
    PlaceParams,
    RightStartParams,
    RightStartPlan,
    aligned_previous,
    combine,
    consistency_reward,
    make_target,
    place_reward,
    project_bbox_top,
    right_start_reward,
)

# A camera looking along arm_origin's +x (forward), level: camera x right = -y,
# camera y down = -z, camera z forward = +x.
CAM = HeadCamera(
    rot=np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
    pos=np.array([0.0, 0.0, 0.2]),
    fx=760.0,
    fy=760.0,
    cx=640.0,
    cy=360.0,
)


@pytest.fixture(scope="module")
def fk():
    return ArmFK()


def wall(depth_m: float) -> np.ndarray:
    return np.full((720, 1280), int(depth_m * 1000), np.uint16)


def test_the_bbox_top_lands_on_the_plane_of_the_back():
    point, normal = project_bbox_top(wall(0.5), (600, 300, 680, 420), CAM, top_frac=0.0)
    # Top centre (640, 300): straight ahead in x, 60 px above the centre.
    assert point == pytest.approx([0.0, -60 / 760 * 0.5, 0.5], abs=2e-3)
    assert normal == pytest.approx([0.0, 0.0, -1.0], abs=1e-6)  # toward the camera


def test_a_bbox_without_depth_gives_no_target():
    assert project_bbox_top(np.zeros((720, 1280), np.uint16), (600, 300, 680, 420), CAM) is None


def test_the_target_is_put_in_arm_origin():
    t = make_target(wall(0.5), (600, 300, 680, 420), CAM, PlaceParams(top_frac=0.0))
    assert t.point == pytest.approx([0.5, 0.0, 0.2 + 60 / 760 * 0.5], abs=2e-3)
    assert t.normal == pytest.approx([-1.0, 0.0, 0.0], abs=1e-6)  # back toward the robot
    along, out = t.distances(t.point + [0.02, 0.03, 0.0])
    assert along == pytest.approx(0.03) and out == pytest.approx(-0.02)


def test_the_fingertip_chain_matches_mujoco(fk):
    rng = np.random.default_rng(1)
    for _ in range(5):
        q = rng.uniform(-1, 1, 16)
        got = fk.torch_point("left", torch.tensor(q[8:15]), FINGERTIP_LOCAL).numpy()
        assert got == pytest.approx(fk.point(q, "left", FINGERTIP_LOCAL), abs=1e-9)


def test_the_placement_reward_leads_the_fingertips_onto_the_target(fk):
    q = np.zeros(16)
    tip = fk.point(q, "left", FINGERTIP_LOCAL)
    t = make_target(wall(0.5), (600, 300, 680, 420), CAM, PlaceParams(top_frac=0.0))
    t.point = tip + 0.01 * t.normal  # the fingertips 1 cm into the back there: the aim
    actions = torch.tensor(np.tile(q, (1, 30, 1)), dtype=torch.float64, requires_grad=True)
    assert float(place_reward(fk, t, np.ones(30))(actions)) == pytest.approx(0.0, abs=1e-9)
    t.point = tip + 0.01 * t.normal + np.array([0.0, 0.03, 0.0])  # 3 cm to the side
    # pseudo-Huber: sqrt(1 + 3^2) - 1, never steeper than 1 per cm
    assert float(place_reward(fk, t, np.ones(30))(actions)) == pytest.approx(-(10**0.5 - 1), rel=1e-6)


def test_the_previous_chunk_is_read_at_this_chunks_times():
    prev = np.arange(30, dtype=float)[:, None] * np.ones((1, 16))
    ref, mask = aligned_previous(prev, 10.0, 10.0 + 10 / 30, 30, 1 / 30)
    assert mask[:20].all() and not mask[20:].any()
    assert ref[0, 0] == pytest.approx(10.0) and ref[19, 0] == pytest.approx(29.0)
    assert aligned_previous(None, None, 0.0, 30, 1 / 30) is None


def test_the_consistency_reward_is_zero_on_the_previous_chunk_and_bounded_off_it():
    prev = np.zeros((30, 16))
    keep = consistency_reward(aligned_previous(prev, 0.0, 0.0, 30, 1 / 30), rad_scale=0.05)
    assert float(keep(torch.zeros(1, 30, 16, dtype=torch.float64))) == pytest.approx(0.0)
    off = torch.zeros(1, 30, 16, dtype=torch.float64)
    off[0, :, 0] = 0.15  # 3 scales on one joint
    assert float(keep(off)) == pytest.approx(-(10**0.5 - 1), rel=1e-6)
    both = combine(keep, None, keep)
    assert float(both(off)) == pytest.approx(-2 * (10**0.5 - 1), rel=1e-6)


def test_contact_needs_the_back_and_stillness():
    t = make_target(wall(0.5), (600, 300, 680, 420), CAM, PlaceParams(top_frac=0.0))
    det = ContactDetector(PlaceParams())
    wrist = np.zeros(3)
    far = t.point + 0.10 * t.normal  # 10 cm off the back
    assert not any(det.update(k / 50, far, wrist, t) for k in range(40))
    det.reset()  # hovering 1 cm off the back: not touching (the camera's pose is good to ~1.5 cm)
    assert not any(det.update(k / 50, t.point + 0.01 * t.normal, wrist, t) for k in range(40))
    det.reset()
    pressed = t.point - 0.005 * t.normal  # 0.5 cm past the plane
    fired = [det.update(k / 50, pressed, wrist, t) for k in range(40)]
    assert not any(fired[:10]) and fired[-1]
    det.reset()  # moving along the back: not yet
    assert not any(det.update(k / 50, pressed, wrist + [0, 0.003 * k, 0], t) for k in range(40))


def test_the_right_start_plan_walks_to_the_press_point(fk):
    plan = RightStartPlan(10.0, np.zeros(3), np.array([0.0, 0.0, -0.2]), RightStartParams(duration_s=2.0))
    assert plan.target(10.0) == pytest.approx([0, 0, 0])
    assert plan.target(11.0) == pytest.approx([0, 0, -0.1])
    assert plan.target(20.0) == pytest.approx([0, 0, -0.2])
    q = np.zeros(16)
    right = fk.wrists(q)["right"]
    w, targets = RightStartPlan(0.0, right, right, RightStartParams()).step_targets(0.0, 30, 1 / 30)
    actions = torch.tensor(np.tile(q, (1, 30, 1)), dtype=torch.float64)
    assert float(right_start_reward(fk, targets, w)(actions)) == pytest.approx(0.0, abs=1e-9)
