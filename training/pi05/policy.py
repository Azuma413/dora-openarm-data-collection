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

    @classmethod
    def load(cls, ckpt_dir, device="cuda", history_rate_hz: float = 10.0, precision: str = "bf16"):
        """precision="bf16": ~9 GB GPU; "fp32": ~17 GB, numerically identical to training-time
        evaluation (fp32 weights + bf16 autocast)."""
        if precision not in ("bf16", "fp32"):
            raise ValueError("precision must be 'bf16' or 'fp32'")
        ckpt_dir = Path(ckpt_dir)
        meta = json.loads((ckpt_dir / "policy_config.json").read_text())
        cfg = PreTrainedConfig.from_pretrained(ckpt_dir)
        cfg.device = "cpu"  # build and convert on the CPU, then move (keeps GPU peak at the bf16 size)
        cfg.gradient_checkpointing = False
        policy = OpenArmPI05Policy(cfg)
        cfg.device = device
        sd = load_file(str(ckpt_dir / "model.safetensors"))
        policy.model.load_state_dict(sd, strict=True)  # copy_ casts bf16 -> the fp32 params
        del sd
        model = policy.model
        if precision == "bf16":
            # bf16 weights except the vision path and norms (LeRobot's mixed layout), new modules fp32.
            model.paligemma_with_expert.to_bfloat16_for_selected_params(torch.bfloat16)
            for m in model.extra_modules():
                m.float()
            for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
                getattr(model, name).to(torch.bfloat16)
        # Rotary inverse frequencies stay fp32 as in training (bf16 inv_freq skews long-range angles).
        for mod in model.modules():
            if isinstance(getattr(mod, "inv_freq", None), torch.Tensor):
                mod.inv_freq = mod.inv_freq.float()
            if isinstance(getattr(mod, "original_inv_freq", None), torch.Tensor):
                mod.original_inv_freq = mod.original_inv_freq.float()
        model.to(device).eval()
        tok = AutoTokenizer.from_pretrained(ckpt_dir / "tokenizer")
        return cls(policy, cfg, meta, tok, device, history_rate_hz)

    def reset(self):
        self.history.reset()

    def observe_state(self, t: float, state):
        self.history.push(t, state)

    @torch.no_grad()
    def predict(self, t: float, head_left_rgb, wrist_right_rgb, state, bbox_xyxy_1280, noise=None, num_steps=10):
        state = np.asarray(state, np.float32)
        hist, ages, mask = self.history.query(t)
        head = letterbox(draw_bbox(resize_camera(head_left_rgb, "head_left"), bbox_xyxy_1280))
        wrist = letterbox(resize_camera(wrist_right_rgb, "wrist_right"))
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
        if noise is not None:
            noise = torch.as_tensor(noise, dtype=torch.float32, device=dev).reshape(1, HORIZON, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a = self.model.sample_actions([img(head), img(wrist)], [ones, ones], enc["input_ids"].to(dev),
                                          enc["attention_mask"].bool().to(dev), states=extra, noise=noise,
                                          num_steps=num_steps)
        return self.an.unnorm(a[0, :, :ACT_DIM].float().cpu().numpy())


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
