import numpy as np
import pytest
import torch

from dora_openarm_policy.lift import ArmFK, LiftParams, LiftPlan, PressDetector, lift_reward


@pytest.fixture(scope="module")
def fk():
    return ArmFK()


def test_the_torch_chain_matches_mujoco(fk):
    assert fk.check(trials=10) < 1e-9


def test_the_press_waits_hold_s_with_the_right_hand_at_the_press_point(fk):
    det = PressDetector(LiftParams(hold_s=5.0))
    left = np.array([0.28, 0.08, -0.14])
    right = np.array([0.29, 0.03, -0.26])  # 12 cm below, 5 cm apart
    # Still for 0.5 s starts the press; it fires 5 s later, the right hand rubbing
    # (moving at the press point) meanwhile.
    fired = [det.update(t / 50, right + (0 if t < 30 else 0.004 * np.sin(t / 3)) * np.array([1, 0, 0]), left) for t in range(300)]
    assert not any(fired[:270]) and fired[-1]
    # Leaving the press point starts it over.
    det.reset()
    out = [det.update(t / 50, right, left) for t in range(150)]
    out += [det.update(t / 50, right + [0, -0.3, 0], left) for t in range(150, 160)]
    out += [det.update(t / 50, right, left) for t in range(160, 300)]
    assert not any(out)


def test_the_press_needs_both_hands_still_and_the_right_one_below(fk):
    det = PressDetector(LiftParams(hold_s=0.0))
    left = np.array([0.28, 0.08, -0.14])
    right = np.array([0.29, 0.03, -0.26])  # 12 cm below, 5 cm apart
    fired = [det.update(t / 50, right, left) for t in range(40)]  # 0.8 s still
    assert not any(fired[:20]) and fired[-1]
    # Moving: not a press.
    det.reset()
    assert not any(det.update(t / 50, right + [0.002 * t, 0, 0], left) for t in range(40))
    # Still but beside, not below.
    det.reset()
    assert not any(det.update(t / 50, left + [0, -0.05, 0.0], left) for t in range(40))


def test_the_plan_rises_over_its_window_only():
    p = LiftParams(height_m=0.10, duration_s=1.0)
    plan = LiftPlan(10.0, np.array([0.3, 0.1, -0.1]), p)
    weights, targets = plan.step_targets(10.5, 30, 1 / 30)
    # From 10.5 s, steps up to 11.0 s are in the window (16 of them).
    assert weights.sum() == 16 and weights[15] == 1 and weights[16] == 0
    assert targets[0][2] == pytest.approx(-0.05) and targets[15][2] == pytest.approx(0.0)
    np.testing.assert_allclose(targets[:, :2], [[0.3, 0.1]] * 30)


def test_the_reward_gradient_lifts_the_left_wrist_and_leaves_the_right_arm(fk):
    q = np.array([0.3, 0.1, -0.4, 1.4, -0.2, 0.3, -0.5, -0.47, -0.2, 0.05, 0.1, 1.8, -1.3, 0.1, 0.6, 0.0])
    start = fk.wrists(q)["left"]
    plan = LiftPlan(0.0, start, LiftParams())
    weights, targets = plan.step_targets(0.0, 30, 1 / 30)
    reward = lift_reward(fk, weights, targets, xy_weight=1.0)
    actions = torch.tensor(np.tile(q, (30, 1))[None], dtype=torch.float64, requires_grad=True)
    (grad,) = torch.autograd.grad(reward(actions), actions)
    assert torch.all(grad[0, :, :8] == 0)  # the right arm is not in the reward
    # A small step along the gradient raises the left wrist at the window's end.
    stepped = (actions + 1e-3 * grad / grad.abs().max()).detach().numpy()[0]
    assert fk.wrists(stepped[29])["left"][2] > start[2]
