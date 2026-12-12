"""Robot-side inference for the pi0.5 OpenArm compress-patch policy.

Everything needed is in one checkpoint folder (`runs/<run>/stepN/`): model.safetensors (bf16 EMA
weights), config.json, policy_config.json (normalisation, instruction), tokenizer/.
Copy that folder plus this directory's common.py / model.py / data.py / policy.py to the robot PC.

    from policy import OpenArmPI05
    pol = OpenArmPI05.load("runs/x/step20000", device="cuda")
    # every control tick (as often as states are measured):
    pol.observe_state(t_monotonic_s, joint_state_16)
    # when a new chunk is needed:
    chunk = pol.predict(t_monotonic_s, head_left_rgb_720x1280, wrist_right_rgb_600x960, joint_state_16, bbox_xyxy)
    # chunk: (30, 16) absolute joint targets at 30 Hz, same order as observation.state

Images must be RGB uint8 (ZED gives BGRA: cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)). The bbox is in
head_left pixels at 1280x720 and is drawn by this wrapper; do not draw it yourself.
Call `reset()` at the start of every episode (clears the proprio memory).
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from lerobot.configs import PreTrainedConfig

from common import ACT_DIM, HORIZON, Normalizer, ProprioHistory, bbox_features, draw_bbox, letterbox, resize_camera
from data import build_prompt
from model import OpenArmPI05Policy


class OpenArmPI05:
    def __init__(self, policy, cfg, meta, tokenizer, device, history_rate_hz):
        self.policy, self.model, self.cfg, self.meta = policy, policy.model, cfg, meta
        self.tok, self.device = tokenizer, device
        self.sn = Normalizer.from_json(meta["state_norm"])
        self.an = Normalizer.from_json(meta["action_norm"])
        self.instruction = meta["instruction"]
        self.history = ProprioHistory(rate_hz=history_rate_hz)
        self._lock = threading.Lock()  # states arrive on another thread than the inference

    @classmethod
    def load(cls, ckpt_dir, device="cuda", history_rate_hz: float = 10.0, precision: str = "bf16"):
        """precision="bf16": ~9 GB GPU; "fp32": ~20 GB, numerically identical to training-time
        evaluation (fp32 weights + bf16 autocast)."""
        if precision not in ("bf16", "fp32"):
            raise ValueError("precision must be 'bf16' or 'fp32'")
        ckpt_dir = Path(ckpt_dir)
        meta = json.loads((ckpt_dir / "policy_config.json").read_text())
        cfg = PreTrainedConfig.from_pretrained(ckpt_dir)
        from safetensors import safe_open

        with safe_open(str(ckpt_dir / "model.safetensors"), "pt") as f:
            gated = "proprio_memory.gate_raw" in f.keys()
            in_dim = f.get_slice("proprio_memory.in_proj.weight").get_shape()[1]
        # The first run (runs/pi05_bbox_mem) used AIRoA-0's gate and absolute history states.
        cfg.openarm_memory_output = "gate" if gated else "scaled"
        cfg.openarm_memory_features = "absolute" if in_dim == ACT_DIM else "delta"
        cfg.device = "cpu"  # build and convert on the CPU, then move (keeps GPU peak at the bf16 size)
        cfg.gradient_checkpointing = False
        # Every parameter is overwritten by the strict load below, so skip the random init
        # (minutes for 4B parameters on a CPU). Buffers computed in __init__ (RoPE inv_freq,
        # Gemma's embed_scale) do not go through the init functions and stay as built.
        from transformers.initialization import no_init_weights

        with no_init_weights():
            policy = OpenArmPI05Policy(cfg)
        cfg.device = device
        model = policy.model
        # Rotary inverse frequencies stay exactly as built, in fp32 as in training: the bf16
        # conversion below would round them (bf16 inv_freq skews long-range angles).
        rotary = {name: buf.detach().clone() for name, buf in model.named_buffers() if name.endswith("inv_freq")}
        if precision == "bf16":
            # bf16 weights except the vision path and norms (LeRobot's mixed layout), new modules fp32.
            model.paligemma_with_expert.to_bfloat16_for_selected_params(torch.bfloat16)
            for m in model.extra_modules():
                m.float()
            for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
                getattr(model, name).to(torch.bfloat16)
        for name, value in rotary.items():
            owner, attr = name.rsplit(".", 1)
            setattr(model.get_submodule(owner), attr, value.float())
        # Weights last, into the final dtypes (the file is bf16: a plain copy for bf16 params).
        sd = load_file(str(ckpt_dir / "model.safetensors"))
        model.load_state_dict(sd, strict=True)
        del sd
        model.to(device).eval()
        tok = AutoTokenizer.from_pretrained(ckpt_dir / "tokenizer")
        return cls(policy, cfg, meta, tok, device, history_rate_hz)

    def reset(self):
        """Start of an episode: the proprio memory starts empty, as at frame 0 in training."""
        with self._lock:
            self.history.reset()

    def observe_state(self, t: float, state):
        """Every measured state (t: monotonic seconds), from any thread."""
        with self._lock:
            self.history.push(t, state)

    def images(self, head_left_rgb, wrist_right_rgb, bbox_xyxy_1280):
        """The two 224x224 RGB images the network sees (bbox drawn on head_left)."""
        head = letterbox(draw_bbox(resize_camera(head_left_rgb, "head_left"), bbox_xyxy_1280))
        wrist = letterbox(resize_camera(wrist_right_rgb, "wrist_right"))
        return head, wrist

    def prepare(self, t: float, head_left_rgb, wrist_right_rgb, state, bbox_xyxy_1280):
        """Model inputs (images, img_masks, tokens, masks, extra) for one observation at time t."""
        state = np.asarray(state, np.float32)
        with self._lock:
            hist, ages, mask = self.history.query(t)
        head, wrist = self.images(head_left_rgb, wrist_right_rgb, bbox_xyxy_1280)
        s_norm = self.sn.norm(state)
        enc = self.tok([build_prompt(s_norm, self.instruction)], max_length=self.cfg.tokenizer_max_length,
                       truncation=True, padding="max_length", padding_side="right", return_tensors="pt")
        dev = self.device

        def img(x):
            return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(dev).float() / 127.5 - 1.0

        ones = torch.ones(1, dtype=torch.bool, device=dev)
        extra = {
            "hist": torch.from_numpy(np.where(mask[:, None], self.sn.norm(hist), 0.0).astype(np.float32))[None].to(dev),
            "hist_age": torch.from_numpy(ages)[None].to(dev),
            "hist_mask": torch.from_numpy(mask)[None].to(dev),
            "state": torch.from_numpy(s_norm)[None].to(dev),
            "bbox": torch.from_numpy(bbox_features(bbox_xyxy_1280))[None].to(dev),
        }
        return ([img(head), img(wrist)], [ones, ones], enc["input_ids"].to(dev),
                enc["attention_mask"].bool().to(dev), extra)

    def _noise(self, noise):
        if noise is None:
            return None
        return torch.as_tensor(noise, dtype=torch.float32, device=self.device).reshape(1, HORIZON, -1)

    @torch.no_grad()
    def predict(self, t: float, head_left_rgb, wrist_right_rgb, state, bbox_xyxy_1280, noise=None, num_steps=10):
        """(30, 16) absolute joint targets. noise: (30, 32) starting noise (None: fresh)."""
        images, img_masks, tokens, masks, extra = self.prepare(t, head_left_rgb, wrist_right_rgb, state,
                                                               bbox_xyxy_1280)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a = self.model.sample_actions(images, img_masks, tokens, masks, states=extra, noise=self._noise(noise),
                                          num_steps=num_steps)
        return self.an.unnorm(a[0, :, :ACT_DIM].float().cpu().numpy())

    def predict_steered(self, t: float, head_left_rgb, wrist_right_rgb, state, bbox_xyxy_1280, reward,
                        guidance: float, refine: int = 1, noise=None, num_steps=10):
        """predict() with VLS gradient guidance (docs/vls.pdf, Eq. 5) of the frozen flow.

        The same Euler schedule as LeRobot's sample_actions (noise at t=1, x <- x + dt v, dt = -1/N,
        prefix KV cache computed once). At every step the reward's gradient, taken at the step's
        estimate of the clean chunk (x - t v), is added to that estimate through the velocity
        (v <- v - guidance * grad), `refine` times per step. `reward(actions)` takes (1, 30, 16)
        unnormalised joint targets (float64, CPU, differentiable) and returns a scalar."""
        from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks

        m = self.model
        images, img_masks, tokens, masks, extra = self.prepare(t, head_left_rgb, wrist_right_rgb, state,
                                                               bbox_xyxy_1280)
        x = self._noise(noise)
        if x is None:
            x = torch.randn(1, HORIZON, m.config.max_action_dim, device=self.device)
        lo = torch.as_tensor(self.an.lo, dtype=torch.float64)
        span = torch.as_tensor(self.an.span, dtype=torch.float64)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            prefix_embs, prefix_pad, prefix_att = m.embed_prefix(images, img_masks, tokens, masks, states=extra)
            att_2d = make_att_2d_masks(prefix_pad, prefix_att)
            pos = torch.cumsum(prefix_pad, dim=1) - 1
            m.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
            _, past = m.paligemma_with_expert.forward(attention_mask=m._prepare_attention_masks_4d(att_2d),
                                                      position_ids=pos, past_key_values=None,
                                                      inputs_embeds=[prefix_embs, None], use_cache=True)
        dt = -1.0 / num_steps
        for k in range(num_steps):
            tk = 1.0 + k * dt
            time_k = torch.full((1,), tk, dtype=torch.float32, device=self.device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                v = m.denoise_step(prefix_pad, past, x, time_k)  # autocast dtype, as sample_actions adds it
            for _ in range(max(1, refine) if guidance > 0 else 0):
                v = v.float()
                end = (x - tk * v)[:, :, :ACT_DIM].detach().cpu().double().requires_grad_(True)
                (grad,) = torch.autograd.grad(reward((end + 1) / 2 * span + lo), end)
                g = torch.zeros_like(v)
                g[:, :, :ACT_DIM] = grad.to(device=self.device, dtype=torch.float32)
                v = v - guidance * g
            x = x + dt * v
        return self.an.unnorm(x[0, :, :ACT_DIM].float().cpu().numpy())


if __name__ == "__main__":  # latency check: python policy.py runs/x/stepN [bf16|fp32]
    import sys

    pol = OpenArmPI05.load(sys.argv[1], precision=sys.argv[2] if len(sys.argv) > 2 else "bf16")
    rng = np.random.default_rng(0)
    head = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    wrist = rng.integers(0, 255, (600, 960, 3), dtype=np.uint8)
    st = np.zeros(ACT_DIM, np.float32)
    for k in range(40):
        pol.observe_state(k / 30, st)
    ts = []
    for k in range(10):
        torch.cuda.synchronize()
        t0 = time.time()
        out = pol.predict(40 / 30, head, wrist, st, [500, 300, 640, 480])
        torch.cuda.synchronize()
        ts.append(time.time() - t0)
    print("chunk", out.shape, f"latency {np.median(ts[2:]) * 1000:.0f} ms, peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
