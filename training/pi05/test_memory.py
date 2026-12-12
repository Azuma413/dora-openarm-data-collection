"""CPU checks that the PyTorch proprio memory and history sampler keep AIRoA-0's invariants
(mirrors airoa-org/AIRoA-0 tests/test_proprio_model.py and tests/test_proprio_data.py).

    .venv/bin/python -m pytest -q test_memory.py
"""

import numpy as np
import pytest
import torch

from common import HISTORY_RATES_HZ, ProprioHistory, gather_history, resampling_plan, sample_history_schedule
from model import ProprioMemory, time_encoding

WIDTH = 32


def inputs(b=1):
    g = torch.Generator().manual_seed(0)
    hist = torch.randn(b, 10, 16, generator=g)
    ages = torch.arange(1, 11, dtype=torch.float32)[None].repeat(b, 1) / 10
    mask = torch.ones(b, 10, dtype=torch.bool)
    mask[:, 7:] = False
    hist[:, 7:] = 0
    state = torch.randn(b, 16, generator=g)
    prompt = torch.randn(b, 5, WIDTH, generator=g)
    pmask = torch.ones(b, 5, dtype=torch.bool)
    return hist, ages, mask, state, prompt, pmask


def module(gate=0.5, output="gate"):
    torch.manual_seed(0)
    m = ProprioMemory(WIDTH, hidden=8, output=output)
    if output == "gate":
        with torch.no_grad():
            m.gate_raw.fill_(gate)
    else:
        m.set_scale(8.0)  # gain 0.8, as with pi0.5's language tokens (RMS 8.07)
    return m


def test_time_encoding_periods():
    e = time_encoding(torch.tensor([0.0, 0.1]), 8)
    assert e.shape == (2, 8)
    torch.testing.assert_close(e[0], torch.tensor([0, 0, 0, 0, 1, 1, 1, 1.0]))
    assert abs(float(e[1, 0])) < 1e-5  # 0.1 s is one full period of the fastest frequency


@pytest.mark.parametrize("output", ["scaled", "gate"])
def test_ages_change_memory(output):  # also: the delta features see the current state
    m, (h, a, k, s, p, pm) = module(output=output), inputs()
    base, _ = m(h, a, k, s, p, pm)
    changed, _ = m(h, a * 2, k, s, p, pm)
    assert not torch.equal(base, changed)


@pytest.mark.parametrize("output", ["scaled", "gate"])
def test_padding_does_not_change_memory_and_all_invalid_slots_are_masked(output):
    m, (h, a, k, s, p, pm) = module(output=output), inputs()
    ref, _ = m(h, a, k, s, p, pm)
    h2 = h.clone()
    h2[:, 7:] = 12345
    a2 = a.clone()
    a2[:, 7:] = 99
    out, _ = m(h2, a2, k, s, p, pm)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    tok, mm = m(h, a, torch.zeros_like(k), s, p, pm)
    assert torch.isfinite(tok).all() and not mm.any()


def test_scaled_output_has_its_scale_and_trains_from_the_start():
    m, (h, a, k, s, p, pm) = module(output="scaled"), inputs()
    out, mask = m(h, a, k, s, p, pm)
    assert mask.all()
    torch.testing.assert_close(out.pow(2).mean(-1).sqrt(), torch.full((1, 4), 0.8), rtol=1e-4, atol=1e-4)
    (out * torch.randn_like(out)).sum().backward()
    # every part of the branch gets a gradient at initialisation, the attention's query/key path too
    for branch in (m.in_proj, m.context_proj, m.prompt_proj, m.compressor.key_proj, m.compressor.query_proj,
                   m.compressor.value_proj, m.compressor.out_proj):
        assert any(float(x.grad.abs().max()) > 1e-4 for x in branch.parameters())


def test_zero_gate_then_open_gate_and_gradients():  # the first run's AIRoA-0 gate (output="gate")
    m, (h, a, k, s, p, pm) = module(gate=0.0, output="gate"), inputs()
    out, _ = m(h, a, k, s, p, pm)
    assert torch.equal(out, torch.zeros_like(out))
    out.sum().backward()
    assert float(m.gate_raw.grad) != 0
    assert all(torch.equal(x.grad, torch.zeros_like(x.grad)) for x in m.in_proj.parameters())
    m.zero_grad()
    with torch.no_grad():
        m.gate_raw.fill_(0.5)
    assert not torch.equal(m(h, a, k, s, p, pm)[0], m(h + 0.7, a, k, s, p, pm)[0])
    (m(h, a, k, s, p, pm)[0] ** 2).sum().backward()
    for branch in (m.in_proj, m.compressor):
        grads = [x.grad for x in branch.parameters()]
        assert all(torch.isfinite(g).all() for g in grads) and any((g != 0).any() for g in grads)


def test_schedule_deterministic_and_plan_ordered():
    kw = dict(slots=10, rates_hz=HISTORY_RATES_HZ, dropout=0.25, seed=42, episode=3, frame=50)
    rate, count = sample_history_schedule(**kw)
    assert (rate, count) == sample_history_schedule(**kw)
    assert rate in HISTORY_RATES_HZ and 0 <= count <= 10
    times = np.arange(40) / 30
    plan = resampling_plan(times, 40 / 30, interval=1 / rate, slots=10, count=count)
    sel = [x for x in plan if x is not None]
    assert all(lo == hi and f == 0 and age > 0 for lo, hi, f, age in sel)
    assert len({x[0] for x in sel}) == len(sel)
    assert all(x[3] < y[3] for x, y in zip(sel, sel[1:]))


def test_robot_buffer_matches_training_sampler():
    rng = np.random.default_rng(0)
    times = np.arange(200) / 30
    states = rng.normal(size=(200, 16)).astype(np.float32)
    for rate in HISTORY_RATES_HZ:
        for now_i in (0, 1, 5, 37, 199):
            h = ProprioHistory(rate)
            for t, x in zip(times[:now_i + 1], states[:now_i + 1]):
                h.push(t, x)  # the robot also has the current state; query must ignore it
            got = h.query(times[now_i])
            want = gather_history(times[:now_i], states[:now_i], times[now_i], rate, 10)
            for g, w in zip(got, want):
                np.testing.assert_array_equal(g, w)


def test_delta_features_see_motion_toward_the_current_state():
    m, (h, a, k, s, p, pm) = module(output="scaled"), inputs()
    base, _ = m(h, a, k, s, p, pm)
    moved, _ = m(h, a, k, s + 0.05, p, pm)  # same history, the arm has moved since
    assert not torch.equal(base, moved)
    legacy = ProprioMemory(WIDTH, hidden=8, output="gate", features="absolute")
    assert legacy.in_proj.in_features == 16 and m.in_proj.in_features == 32
