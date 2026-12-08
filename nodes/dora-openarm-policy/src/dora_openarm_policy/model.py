"""Load a policy (small flow, MolmoAct2 or pi0.5) and run it on camera frames.

The model code is imported from the training script itself (``small_flow.py``), so
the network, the bbox drawing and the normalization are the ones it was trained
with, not a copy that can drift.

Inputs, as in training (training/small_flow/small_flow.py, build_cache.py):

* head_left: RGB. The ZED node sends JPEG (cv2 decodes to BGR, from the ZED's
  BGRA), so it is converted to RGB here. ``predict`` resizes it to 256x144 and
  draws the bbox on the resized image, as the cache-based training did.
* wrist_right: RGB, resized to 256x160.
* state: 16 joint positions, right 8 then left 8.
* bbox: x1, y1, x2, y2 in head_left 1280x720 pixels.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BBOX_REF = (1280.0, 720.0)


def load_small_flow_module(path: Path):
    spec = importlib.util.spec_from_file_location("small_flow", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["small_flow"] = module
    spec.loader.exec_module(module)
    return module


def decode_image(
    data: bytes | np.ndarray, encoding: str, width: int | None, height: int | None
) -> np.ndarray:
    """A camera message as HxWx3 uint8 RGB."""
    encoding = (encoding or "").lower()
    buf = (
        np.frombuffer(data, np.uint8) if isinstance(data, (bytes, bytearray)) else np.asarray(data, np.uint8)
    )
    if encoding in ("jpeg", "jpg", "png"):
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"cannot decode a {encoding} image")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if width is None or height is None:
        raise ValueError(f"raw {encoding} image without width/height")
    channels = {"bgra8": 4, "rgba8": 4, "bgr8": 3, "rgb8": 3}.get(encoding)
    if channels is None:
        raise ValueError(f"unsupported encoding {encoding!r}")
    image = buf.reshape(int(height), int(width), channels)
    if encoding == "bgra8":
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    if encoding == "rgba8":
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    if encoding == "bgr8":
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image.copy()


class Policy:
    supports_steering = True  # VLS guidance of its Euler sampler (lift.py)

    def __init__(self, checkpoint: Path, small_flow_py: Path, device: str = "cuda", steps: int = 10) -> None:
        import torch

        self.torch = torch
        self.sf = load_small_flow_module(small_flow_py)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        self.inner = self.sf.SmallFlowPolicy.load(str(checkpoint), device=device)
        self.steps = steps
        self.horizon = int(self.sf.HORIZON)
        ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        self.step_trained = ck.get("step")
        del ck

    def warm_up(self) -> float:
        head = np.zeros((720, 1280, 3), np.uint8)
        wrist = np.zeros((600, 960, 3), np.uint8)
        state = np.zeros(16, np.float32)
        bbox = np.array([500, 300, 700, 450], np.float32)
        for _ in range(3):
            t0 = time.monotonic()
            self.predict(head, wrist, state, bbox)
        return time.monotonic() - t0

    def predict(
        self,
        head_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        state16: np.ndarray,
        bbox_1280: np.ndarray,
        seed: int | None = None,
        reward=None,
        guidance: float = 0.0,
        refine: int = 1,
    ) -> np.ndarray:
        """``seed``: the flow's starting noise; the same seed gives the same chunk for
        the same observation (None: fresh noise). ``reward``: a differentiable
        R(actions (1, H, 16) unnormalized) to steer the flow with (VLS, lift.py)."""
        if seed is not None:
            self.torch.manual_seed(seed)
        if reward is not None and guidance > 0:
            return self._predict_steered(head_rgb, wrist_rgb, state16, bbox_1280, reward, guidance, refine)
        chunk = self.inner.predict(
            head_rgb,
            wrist_rgb,
            np.asarray(state16, np.float32),
            np.asarray(bbox_1280, np.float32),
            steps=self.steps,
        )
        self.torch.cuda.synchronize()
        return np.asarray(chunk, np.float64)

    def _predict_steered(
        self, head_rgb, wrist_rgb, state16, bbox_1280, reward, guidance, refine
    ) -> np.ndarray:
        """SmallFlowPolicy.predict with VLS's gradient guidance (Eq. 5): at every Euler
        step the reward's gradient, taken at the step's estimate of the final chunk
        (x + (1 - t) v), is added to the velocity, ``refine`` times per step."""
        torch, sf, inner = self.torch, self.sf, self.inner
        device = inner.device
        head = cv2.resize(head_rgb, (sf.HEAD_HW[1], sf.HEAD_HW[0]), interpolation=cv2.INTER_AREA)
        head = sf.draw_bbox(head, np.asarray(bbox_1280, np.float32))
        wrist = cv2.resize(wrist_rgb, (sf.WRIST_HW[1], sf.WRIST_HW[0]), interpolation=cv2.INTER_AREA)
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)
        # The reward (a chain of small 3x3 products) runs on the CPU: 2.4 ms per
        # gradient there against 5.5 ms on the GPU.
        lo = torch.as_tensor(inner.an.lo, dtype=torch.float64)
        span = torch.as_tensor(np.maximum(inner.an.hi - inner.an.lo, 1e-6), dtype=torch.float64)
        model = inner.model
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            mem = model.encode(
                t(head).permute(2, 0, 1)[None],
                t(wrist).permute(2, 0, 1)[None],
                t(inner.sn.norm(np.asarray(state16, np.float32)))[None],
                t(sf.bbox_features(np.asarray(bbox_1280, np.float32)))[None],
            ).float()
        x = torch.randn(1, sf.HORIZON, sf.ACT_DIM, device=device)
        steps = self.steps
        for k in range(steps):
            time_k = torch.full((1,), k / steps, device=device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                v = model.velocity(mem, x, time_k).float()
            for _ in range(max(1, refine)):
                end = (x + (1 - k / steps) * v).detach().cpu().double().requires_grad_(True)
                actions = (end + 1) / 2 * span + lo
                (grad,) = torch.autograd.grad(reward(actions), end)
                v = v + guidance * grad.to(device=device, dtype=torch.float32)
            x = x + v / steps
        torch.cuda.synchronize()
        return inner.an.unnorm(x[0].cpu().numpy()).astype(np.float64)

    def model_view(self, head_rgb: np.ndarray, wrist_rgb: np.ndarray, bbox_1280: np.ndarray) -> np.ndarray:
        """What the network sees (head with the bbox drawn over wrist), as BGR for JPEG."""
        hh, hw = self.sf.HEAD_HW
        wh, ww = self.sf.WRIST_HW
        head = cv2.resize(head_rgb, (hw, hh), interpolation=cv2.INTER_AREA)
        head = self.sf.draw_bbox(head, np.asarray(bbox_1280, np.float32))
        wrist = cv2.resize(wrist_rgb, (ww, wh), interpolation=cv2.INTER_AREA)
        width = max(hw, ww)
        pad = lambda im: cv2.copyMakeBorder(im, 0, 0, 0, width - im.shape[1], cv2.BORDER_CONSTANT)
        view = np.vstack([pad(head), pad(wrist)])
        return cv2.cvtColor(view, cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------------------------
# MolmoAct2 (training/molmoact2): the release code's LeRobot policy on a merged checkpoint.

# Exactly what training used (molmoact2_patches.task_instruction with the default green
# overlay): passed through as is, no normalization.
MOLMOACT2_INSTRUCTION = "Apply the compress patch at the location marked by the green box."
MOLMOACT2_NORM_TAG = "openarm_bimanual_bbox"
# molmoact2_patches.draw_bbox: green, 4 px at 1280 px width, anti-aliased, on the
# original-resolution head_left image before any resizing.
MOLMOACT2_BBOX_COLOR = (0, 255, 0)
MOLMOACT2_BBOX_THICKNESS_AT_1280 = 4.0


def draw_bbox_molmoact2(image: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(image).copy()
    if bbox is None or not np.all(np.isfinite(bbox)):
        return out
    h, w = out.shape[:2]
    sx, sy = w / BBOX_REF[0], h / BBOX_REF[1]
    # Written as in molmoact2_patches.draw_bbox, on purpose.
    thickness = max(1, int(round(MOLMOACT2_BBOX_THICKNESS_AT_1280 * w / BBOX_REF[0])))  # noqa: RUF046
    p1 = (int(round(bbox[0] * sx)), int(round(bbox[1] * sy)))  # noqa: RUF046
    p2 = (int(round(bbox[2] * sx)), int(round(bbox[3] * sy)))  # noqa: RUF046
    cv2.rectangle(out, p1, p2, MOLMOACT2_BBOX_COLOR, thickness, lineType=cv2.LINE_AA)
    return out


def _load_into_bf16(checkpoint_dir, model) -> None:
    """Replaces olmo's load_model_state for one merged checkpoint: the fp32 state dict
    is memory-mapped (not read into RAM, 21 GB) and copied into bf16 parameters on the
    GPU tensor by tensor (11 GB instead of 21 GB of VRAM). Buffers stay fp32."""
    import torch

    for p in model.parameters():
        if p.dtype != torch.bfloat16:
            p.data = p.data.to(torch.bfloat16)
    path = Path(checkpoint_dir) / "model.pt"
    if not path.exists():
        candidates = sorted(Path(checkpoint_dir).glob("model*.pt"))
        if len(candidates) != 1:
            raise FileNotFoundError(f"{checkpoint_dir}: expected one model*.pt, found {candidates}")
        path = candidates[0]
    state = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(state)
    del state


class MolmoAct2Runner:
    """Same interface as Policy: predict(head, wrist, state16, bbox) -> (30, 16)."""

    def __init__(
        self, checkpoint: Path, experiments: Path, device: str = "cuda", steps: int | None = None
    ) -> None:
        import torch

        self.torch = torch
        for p in (experiments, experiments / "lerobot" / "src"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        os.environ.setdefault("MOLMO_DATA_DIR", str(Path.home() / ".cache" / "molmo"))
        from lerobot.policies.molmoact2.configuration_molmoact2 import MolmoAct2Config
        from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy
        from olmo.train import checkpointer

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        original = checkpointer.load_model_state
        checkpointer.load_model_state = lambda d, model, cfg=None: _load_into_bf16(d, model)
        # The model is built on the meta device and then materialized with to_empty:
        # make its parameters bf16 while they are still meta, so the GPU never holds
        # the fp32 copy (22 GB peak otherwise).
        original_to_empty = torch.nn.Module.to_empty

        def to_empty_bf16(module, *args, **kwargs):
            for p in module.parameters():
                if p.is_meta and p.dtype == torch.float32:
                    p.data = p.data.to(torch.bfloat16)
            return original_to_empty(module, *args, **kwargs)

        torch.nn.Module.to_empty = to_empty_bf16
        try:
            config = MolmoAct2Config(
                checkpoint_path=str(checkpoint),
                device=device,
                norm_tag=MOLMOACT2_NORM_TAG,
                num_steps=steps,
                enable_depth_reasoning=False,
                enable_inference_cuda_graph=False,
            )
            self.inner = MolmoAct2Policy(config)
        finally:
            checkpointer.load_model_state = original
            torch.nn.Module.to_empty = original_to_empty
        self.horizon = int(self.inner._handles.action_horizon)
        self.step_trained = Path(checkpoint).name
        self.steps = steps

    def warm_up(self) -> float:
        head = np.zeros((720, 1280, 3), np.uint8)
        wrist = np.zeros((600, 960, 3), np.uint8)
        state = np.zeros(16, np.float32)
        bbox = np.array([500, 300, 700, 450], np.float32)
        for _ in range(2):
            t0 = time.monotonic()
            self.predict(head, wrist, state, bbox)
        return time.monotonic() - t0

    def predict(
        self,
        head_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        state16: np.ndarray,
        bbox_1280: np.ndarray,
        seed: int | None = None,
    ) -> np.ndarray:
        torch = self.torch
        generator = None if seed is None else torch.Generator(device="cuda").manual_seed(seed)
        head = draw_bbox_molmoact2(head_rgb, np.asarray(bbox_1280, np.float32))
        observation = {
            # Insertion order is the camera order: head_left, then wrist_right (as trained).
            "observation.images.head_left": head,
            "observation.images.wrist_right": np.ascontiguousarray(wrist_rgb),
            "observation.state": np.asarray(state16, np.float32),
            "task": MOLMOACT2_INSTRUCTION,
        }
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            actions, _, _ = self.inner.generate_action_chunk_from_observations(
                observation, norm_tag=MOLMOACT2_NORM_TAG, num_steps=self.steps, generator=generator
            )
        torch.cuda.synchronize()
        chunk = actions.float().cpu().numpy() if hasattr(actions, "cpu") else np.asarray(actions, np.float32)
        return np.asarray(chunk, np.float64).reshape(-1, chunk.shape[-1])[:, :16]

    def model_view(self, head_rgb: np.ndarray, wrist_rgb: np.ndarray, bbox_1280: np.ndarray) -> np.ndarray:
        head = draw_bbox_molmoact2(head_rgb, np.asarray(bbox_1280, np.float32))
        head = cv2.resize(head, (320, 180), interpolation=cv2.INTER_AREA)
        wrist = cv2.resize(wrist_rgb, (320, 200), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(np.vstack([head, wrist]), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------------------------
# pi0.5 (training/pi05): LeRobot pi0.5 with the bbox token and AIRoA-0's proprio memory.


def _import_pi05(pi05_dir: Path):
    """training/pi05/policy.py and the modules it imports (common, data, model), by path.

    Their names are generic, so the directory is on sys.path only while importing; the
    modules stay in sys.modules. This node's own modules are all package-qualified."""
    pi05_dir = Path(pi05_dir).resolve()
    if not (pi05_dir / "policy.py").exists():
        raise FileNotFoundError(f"{pi05_dir}: no policy.py (PI05_DIR should be training/pi05)")
    for name in ("common", "data", "model", "policy"):
        loaded = sys.modules.get(name)
        if loaded is not None and Path(getattr(loaded, "__file__", "") or "").parent != pi05_dir:
            raise ImportError(f"another module named {name!r} is already imported ({loaded.__file__})")
    sys.path.insert(0, str(pi05_dir))
    try:
        import policy as pi05_policy  # noqa: PLC0415 - training/pi05/policy.py
    finally:
        sys.path.remove(str(pi05_dir))
    return pi05_policy


class Pi05Runner:
    """Same interface as Policy, plus the proprio memory: ``observe_state`` with every
    measured state and ``reset_history`` at the start of an episode.

    The checkpoint folder (training/pi05/runs/<run>/stepN/) holds the bf16 EMA weights,
    config.json, policy_config.json (normalization, instruction) and the tokenizer; the
    preprocessing (resize, letterbox, bbox drawing, prompt, history sampling) is
    training/pi05's own code, imported by path."""

    uses_history = True
    supports_steering = True

    def __init__(
        self,
        checkpoint: Path,
        pi05_dir: Path,
        device: str = "cuda",
        steps: int = 10,
        precision: str = "bf16",
        history_rate_hz: float = 10.0,
    ) -> None:
        import torch

        self.torch = torch
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        self.mod = _import_pi05(pi05_dir)
        self.inner = self.mod.OpenArmPI05.load(
            str(checkpoint), device=device, history_rate_hz=history_rate_hz, precision=precision
        )
        self.device = device
        self.steps = steps
        self.horizon = int(self.inner.cfg.chunk_size)
        self.step_trained = self.inner.meta.get("step")
        self.max_dim = int(self.inner.model.config.max_action_dim)

    def observe_state(self, t: float, state16: np.ndarray) -> None:
        self.inner.observe_state(t, np.asarray(state16, np.float32))

    def reset_history(self) -> None:
        self.inner.reset()

    def warm_up(self) -> float:
        head = np.zeros((720, 1280, 3), np.uint8)
        wrist = np.zeros((600, 960, 3), np.uint8)
        state = np.zeros(16, np.float32)
        bbox = np.array([500, 300, 700, 450], np.float32)
        for _ in range(3):
            t0 = time.monotonic()
            self.predict(head, wrist, state, bbox, seed=0, t_obs=t0)
        return time.monotonic() - t0

    def _noise(self, seed: int | None):
        if seed is None:
            return None
        g = np.random.default_rng(seed)
        return g.standard_normal((self.horizon, self.max_dim)).astype(np.float32)

    def predict(
        self,
        head_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        state16: np.ndarray,
        bbox_1280: np.ndarray,
        seed: int | None = None,
        reward=None,
        guidance: float = 0.0,
        refine: int = 1,
        t_obs: float | None = None,
    ) -> np.ndarray:
        """``t_obs``: monotonic time of the observation; the memory uses the states
        measured before it. ``seed``: the flow's starting noise (None: fresh)."""
        t = time.monotonic() if t_obs is None else t_obs
        args = (t, head_rgb, wrist_rgb, np.asarray(state16, np.float32), np.asarray(bbox_1280, np.float32))
        if reward is not None and guidance > 0:
            chunk = self.inner.predict_steered(
                *args, reward=reward, guidance=guidance, refine=refine, noise=self._noise(seed),
                num_steps=self.steps,
            )
        else:
            chunk = self.inner.predict(*args, noise=self._noise(seed), num_steps=self.steps)
        self.torch.cuda.synchronize()
        return np.asarray(chunk, np.float64)

    def model_view(self, head_rgb: np.ndarray, wrist_rgb: np.ndarray, bbox_1280: np.ndarray) -> np.ndarray:
        """The two 224x224 inputs (head_left with the bbox, wrist_right) side by side, BGR."""
        head, wrist = self.inner.images(head_rgb, wrist_rgb, np.asarray(bbox_1280, np.float32))
        return cv2.cvtColor(np.hstack([head, wrist]), cv2.COLOR_RGB2BGR)
