"""pi0.5 (LeRobot) with bbox conditioning and the AIRoA-0 proprioceptive memory.

Prefix = [head_left image (bbox drawn) | wrist_right image | 4 proprio-memory tokens | 1 bbox token
          | "Task: ..., State: ...;\nAction: "]; the action expert attends to all of it.

The proprio memory is a PyTorch port of AIRoA-0's post-training recipe (Apache-2.0, Copyright 2026
AI Robot Association; github.com/airoa-org/AIRoA-0 @ ab9c7ec, vendor/openpi/src/openpi/models/
pi0.py: TemporalMemoryCompressor, Pi0._build_proprio_memory_tokens,
Pi0._apply_temporal_proprio_prefix_gate, Pi0._compose_prefix_tokens; settings from
src/post_training/configuration.py: hidden_dim 256, 4 memory tokens, no delta features, tokens in
the prefix, prefix_token_scale 0.1, no gate warm-up, elapsed-time encoding):
  history token  = Linear([state, (current - state) x 10]) + time_encoding(age)  (masked -> 0)
  context        = Linear(mean prompt embedding) + Linear(current state)
  queries        = slot embeddings + Linear(context)
  memory         = out_proj(single-head masked attention(queries, history)), zero if no history
  prefix tokens  = RMS-normalised memory x learnable gain (0.1x the language tokens' RMS at the
                   start); padded out of the prefix when the sample has no history at all.
                   AIRoA-0's tanh(memory) * tanh(gate) * 0.1 with the gate at 0 never opened when
                   the branch is new (see ProprioMemory); it is kept as output="gate" only to load
                   the first run's checkpoints.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from lerobot.configs import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, PI05Pytorch

from common import ACT_DIM, HISTORY_SLOTS, HORIZON

PREFIX_SCALE = 0.1
N_MEMORY_TOKENS = 4
MEMORY_HIDDEN = 256
DELTA_SCALE = 10.0  # (state - history) in normalised units, x10
TOKENIZER_MAX_LENGTH = 96


def flax_linear(fan_in: int, fan_out: int) -> nn.Linear:
    """nn.Linear initialised like flax nnx.Linear (lecun_normal kernel, zero bias)."""
    lin = nn.Linear(fan_in, fan_out)
    std = math.sqrt(1.0 / fan_in) / 0.87962566103423978  # truncated-normal variance correction
    nn.init.trunc_normal_(lin.weight, std=std, a=-2 * std, b=2 * std)
    nn.init.zeros_(lin.bias)
    return lin


def time_encoding(age_seconds: torch.Tensor, width: int) -> torch.Tensor:
    """AIRoA-0 proprio_frequency.time_encoding: seconds, periods 0.1 to 100 s (geometric)."""
    periods = torch.logspace(math.log10(0.1), math.log10(100.0), width // 2, device=age_seconds.device,
                             dtype=torch.float32)
    phase = age_seconds.float()[..., None] * (2 * math.pi / periods)
    return torch.cat([phase.sin(), phase.cos()], -1)


def fourier(x: torch.Tensor, n_freq: int, base: float) -> torch.Tensor:
    """(..., k) -> (..., k * 2 * n_freq) sin/cos features with periods base / 2**i."""
    freqs = (2.0 ** torch.arange(n_freq, device=x.device, dtype=torch.float32)) * (2 * math.pi / base)
    a = x.float()[..., None] * freqs
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class TemporalMemoryCompressor(nn.Module):
    def __init__(self, hidden: int, num_slots: int, out_dim: int):
        super().__init__()
        self.slot_embeddings = nn.Parameter(torch.randn(num_slots, hidden) * 0.02)
        self.context_proj = flax_linear(hidden, hidden)
        self.query_proj = flax_linear(hidden, hidden)
        self.key_proj = flax_linear(hidden, hidden)
        self.value_proj = flax_linear(hidden, hidden)
        self.out_proj = flax_linear(hidden, out_dim)

    def forward(self, token_bank, token_mask, context):
        queries = self.slot_embeddings[None] + self.context_proj(context)[:, None]
        q, k, v = self.query_proj(queries), self.key_proj(token_bank), self.value_proj(token_bank)
        logits = torch.einsum("bsd,bnd->bsn", q, k) / math.sqrt(q.shape[-1])
        logits = logits.float().masked_fill(~token_mask[:, None, :], -1e9)
        attn = torch.softmax(logits, -1)
        has_valid = token_mask.any(-1, keepdim=True)  # (b, 1)
        attn = torch.where(has_valid[:, :, None], attn, torch.zeros_like(attn))
        pooled = torch.einsum("bsn,bnd->bsd", attn.to(v.dtype), v)
        pooled = torch.where(has_valid[:, :, None], pooled, torch.zeros_like(pooled))
        return self.out_proj(pooled)


class ScaledTokens(nn.Module):
    """d -> width tokens, RMS-normalised, times a learnable per-channel gain. `set_scale` puts the
    gain at PREFIX_SCALE x the reference RMS once the backbone weights are loaded."""

    def __init__(self, d: int, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, width)
        self.gain = nn.Parameter(torch.ones(width))

    def set_scale(self, ref_rms: float):
        with torch.no_grad():
            self.gain.fill_(PREFIX_SCALE * ref_rms)

    def forward(self, h):
        y = self.proj(self.norm(h))
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)
        return y * self.gain


class ProprioMemory(nn.Module):
    """AIRoA-0's history tokenizer and compressor, with one change at the output.

    output="scaled" (default): the compressed memory is RMS-normalised and multiplied by a
    learnable gain that starts at 0.1x the language tokens' RMS, like the bbox token.
    output="gate" (AIRoA-0, runs/pi05_bbox_mem): tanh(memory) * tanh(gate) * 0.1 with the gate
    starting at 0. Measured on that run: the gate stayed at 0.0036 after 20k steps (its gradient
    changes sign batch to batch), the branch's gradients were ~1e-8 (Adam's eps) and ~1e-16 on
    the query/key path, the tokens sat below Gemma's RMSNorm eps (0.26x the language tokens
    after the norm), and the predictions did not change without the history. A closed gate
    keeps the branch from learning and an untrained branch gives the gate nothing to open for.

    features="delta" (default): each slot is [state, (current - state) x 10] instead of the state
    alone (AIRoA-0's temporal_proprio_use_delta, which its frequency recipe leaves off). Measured
    with a state-only MLP on this data: the 10 Hz history as deltas cuts the validation chunk MSE
    from 0.107 to 0.036 (0.060 vs 0.138 where the right arm restarts after a hold); the same
    history as absolute states only to 0.101. features="absolute" loads the first run."""

    def __init__(self, width: int, state_dim: int = ACT_DIM, hidden: int = MEMORY_HIDDEN,
                 n_tokens: int = N_MEMORY_TOKENS, prefix_scale: float = PREFIX_SCALE, output: str = "scaled",
                 features: str = "delta"):
        super().__init__()
        if output not in ("scaled", "gate"):
            raise ValueError(f"unknown memory output {output!r}")
        if features not in ("delta", "absolute"):
            raise ValueError(f"unknown memory features {features!r}")
        self.hidden, self.prefix_scale, self.output, self.features = hidden, prefix_scale, output, features
        self.prompt_proj = flax_linear(width, hidden)  # temporal_prompt_proj
        in_dim = 2 * state_dim if features == "delta" else state_dim
        self.in_proj = flax_linear(in_dim, hidden)  # proprio_memory_in_proj
        self.context_proj = flax_linear(state_dim, hidden)  # proprio_memory_context_proj
        self.compressor = TemporalMemoryCompressor(hidden, n_tokens, width)
        if output == "gate":
            self.gate_raw = nn.Parameter(torch.zeros(()))  # temporal_proprio_prefix_gate_raw
        else:
            self.gain = nn.Parameter(torch.ones(width))  # set by set_scale once the backbone is loaded

    def set_scale(self, ref_rms: float):
        if self.output == "scaled":
            with torch.no_grad():
                self.gain.fill_(self.prefix_scale * ref_rms)

    def scale(self) -> float:
        """Current output scale (mean gain, or the gate's tanh(g) * 0.1)."""
        if self.output == "gate":
            return float(torch.tanh(self.gate_raw.detach()) * self.prefix_scale)
        return float(self.gain.detach().abs().mean())

    def forward(self, hist, ages, mask, state, prompt_tokens, prompt_mask):
        """hist (B,S,16) normalised measured states (zeros where masked), ages (B,S) s, mask (B,S),
        state (B,16) normalised current state, prompt_tokens (B,L,width) embedded prompt."""
        mask = mask.bool()
        feats = hist.float()
        if self.features == "delta":
            # AIRoA-0's temporal_proprio_use_delta ([history, state - history]), the delta scaled up:
            # 0.1-1 s of motion is a few hundredths in normalised units.
            delta = (state.float()[:, None, :] - feats) * DELTA_SCALE
            feats = torch.cat([feats, torch.where(mask[..., None], delta, torch.zeros_like(delta))], -1)
        tok = self.in_proj(feats) + time_encoding(ages, self.hidden)
        tok = torch.where(mask[..., None], tok, torch.zeros_like(tok))
        pm = prompt_mask.to(prompt_tokens.dtype)[..., None]
        summary = (prompt_tokens * pm).sum(1) / pm.sum(1).clamp_min(1.0)
        context = self.prompt_proj(summary.float()) + self.context_proj(state.float())
        mem = self.compressor(tok, mask, context).float()
        mem_mask = mask.any(-1, keepdim=True).expand(-1, mem.shape[1])
        if self.output == "gate":
            return torch.tanh(mem) * (torch.tanh(self.gate_raw) * self.prefix_scale), mem_mask
        mem = mem * torch.rsqrt(mem.pow(2).mean(-1, keepdim=True) + 1e-6)  # 0 stays 0 (no history)
        return mem * self.gain, mem_mask


class BBoxToken(nn.Module):
    """Not part of AIRoA-0: the target box coordinates as one prefix token (the box is also drawn)."""

    def __init__(self, width: int, d: int = 512, n_freq: int = 8):
        super().__init__()
        self.n_freq = n_freq
        self.mlp = nn.Sequential(nn.Linear(4 + 4 * 2 * n_freq, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.out = ScaledTokens(d, width)

    def forward(self, bbox):
        """bbox (B,4) normalised [cx, cy, w, h] -> (B,1,width)."""
        x = torch.cat([bbox.float(), fourier(bbox, self.n_freq, base=2.0)], -1)
        return self.out(self.mlp(x))[:, None]


class OpenArmPI05Model(PI05Pytorch):
    """PI05Pytorch whose prefix also carries the proprio-memory and bbox tokens.

    The extra inputs travel through PI05Pytorch.forward / sample_actions in the `states`
    argument as a dict: hist (B,S,16), hist_age (B,S), hist_mask (B,S), state (B,16), bbox (B,4)."""

    def __init__(self, config, rtc_processor=None):
        super().__init__(config, rtc_processor=rtc_processor)
        width = self.paligemma_with_expert.paligemma.config.text_config.hidden_size
        # "gate" / "absolute" only to load checkpoints of the first run (set by policy.OpenArmPI05.load).
        self.proprio_memory = ProprioMemory(width, output=getattr(config, "openarm_memory_output", "scaled"),
                                            features=getattr(config, "openarm_memory_features", "delta"))
        self.bbox_token = BBoxToken(width)

    def extra_modules(self):
        return [self.proprio_memory, self.bbox_token]

    @torch.no_grad()
    def init_extra_token_scale(self) -> float:
        """bbox and memory token scale: 0.1x the RMS of language tokens as they enter the
        transformer (Gemma scales looked-up embeddings by sqrt(width) inside the embedding module)."""
        emb = self.paligemma_with_expert.paligemma.model.language_model.get_input_embeddings()
        ids = torch.arange(0, emb.num_embeddings, 97, device=emb.weight.device)[None]
        x = self.paligemma_with_expert.embed_language_tokens(ids).float()
        ref = float(x.pow(2).mean(-1).sqrt().mean())
        self.bbox_token.out.set_scale(ref)
        self.proprio_memory.set_scale(ref)
        return ref

    def embed_prefix(self, images, img_masks, tokens, masks, states=None, state_masks=None):
        """images | proprio memory | bbox token | language (AIRoA-0 order: memory before the prompt)."""
        if not isinstance(states, dict):
            raise ValueError("OpenArmPI05Model needs the extra inputs dict in `states`")
        embs, pad_masks, att = [], [], []
        for img_emb, img_mask in zip(self._embed_images(images, img_masks), img_masks, strict=True):
            b, n = img_emb.shape[:2]
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(b, n))
            att += [0] * n
        lang = self._apply_checkpoint(self.paligemma_with_expert.embed_language_tokens, tokens)
        mem, mem_mask = self.proprio_memory(states["hist"], states["hist_age"], states["hist_mask"],
                                            states["state"], lang, masks)
        box = self.bbox_token(states["bbox"])
        b = box.shape[0]
        for x, m in ((mem, mem_mask), (box, torch.ones(b, 1, dtype=torch.bool, device=box.device)), (lang, masks)):
            embs.append(x.to(lang.dtype))
            pad_masks.append(m.bool())
            att += [0] * x.shape[1]
        embs = torch.cat([e.to(lang.dtype) for e in embs], 1)
        pad_masks = torch.cat(pad_masks, 1)
        att_masks = torch.tensor(att, dtype=torch.bool, device=pad_masks.device)[None].expand(b, len(att))
        return embs, pad_masks, att_masks


class OpenArmPI05Policy(PI05Policy):
    model_class = OpenArmPI05Model


def make_config(base: str = "lerobot/pi05_base", device: str = "cuda", gradient_checkpointing: bool = True):
    cfg = PreTrainedConfig.from_pretrained(base)
    cfg.device = device
    cfg.dtype = torch.float32  # fp32 master weights; bf16 autocast in the training loop
    cfg.chunk_size = HORIZON
    cfg.n_action_steps = HORIZON
    cfg.tokenizer_max_length = TOKENIZER_MAX_LENGTH
    cfg.gradient_checkpointing = gradient_checkpointing
    cfg.compile_model = False
    cfg.use_proprioceptive_memory = False  # ours replaces LeRobot's MEM variant
    cfg.use_visual_memory = False
    cfg.input_features = {
        "observation.images.base_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        "observation.images.right_wrist_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(ACT_DIM,)),
    }
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACT_DIM,))}
    return cfg


def load_pretrained(base: str = "lerobot/pi05_base", device: str = "cuda", gradient_checkpointing: bool = True):
    """pi0.5 base weights into OpenArmPI05Model; the new modules stay freshly initialised."""
    cfg = make_config(base, device, gradient_checkpointing)
    policy = OpenArmPI05Policy.from_pretrained(base, config=cfg, strict=False)
    verify_pretrained_loaded(policy, base)
    ref = policy.model.init_extra_token_scale()
    return policy, cfg, ref


@torch.no_grad()
def verify_pretrained_loaded(policy, base):
    """from_pretrained(strict=False) returns a random model if loading fails; fail loudly instead.
    Every checkpoint tensor must equal the model tensor of the same name (LeRobot renames the
    SigLIP keys `vision_tower.vision_model.X` -> `vision_tower.X` on load), and the only model
    tensors without a checkpoint counterpart must be the new modules."""
    from safetensors.torch import load_file
    from transformers.utils import cached_file

    ckpt = policy._convert_openpi_state_dict(load_file(cached_file(base, "model.safetensors")))
    ckpt = {k.replace("vision_tower.vision_model.", "vision_tower."): v for k, v in ckpt.items()}
    msd = policy.state_dict()
    new = ("model.proprio_memory.", "model.bbox_token.")
    unloaded = [k for k in msd if k not in ckpt and not k.startswith(new)]
    absent = [k for k in ckpt if k not in msd]
    differ = [k for k in ckpt if k in msd and not torch.equal(ckpt[k].to(msd[k].dtype).cpu(), msd[k].cpu())]
    if unloaded or absent or differ:
        raise RuntimeError(f"pretrained load mismatch: unloaded={unloaded[:5]} ({len(unloaded)}), "
                           f"absent={absent[:5]} ({len(absent)}), differ={differ[:5]} ({len(differ)})")


def build_empty(cfg):
    """Model skeleton for loading a fine-tuned checkpoint (no pretrained download)."""
    policy = OpenArmPI05Policy(cfg)
    return policy


def masked_flow_loss(model: OpenArmPI05Model, images, img_masks, tokens, masks, extra, actions, valid,
                     noise=None, time=None):
    """Flow-matching MSE over valid chunk steps and the 16 real action dims.

    actions (B,H,16) normalised; valid (B,H) bool. Returns (loss, per-sample loss)."""
    b = actions.shape[0]
    act = F.pad(actions, (0, model.config.max_action_dim - ACT_DIM))
    if noise is None:
        noise = model.sample_noise(act.shape, act.device)
    if time is None:
        time = model.sample_time(b, act.device)
    losses = model.forward(images, img_masks, tokens, masks, act, noise, time, states=extra)
    losses = losses[:, :, :ACT_DIM]
    m = valid.float()[..., None]
    per_sample = (losses * m).sum((1, 2)) / (m.sum((1, 2)) * ACT_DIM).clamp_min(1.0)
    loss = (losses * m).sum() / (m.sum() * ACT_DIM).clamp_min(1.0)
    return loss, per_sample


__all__ = ["OpenArmPI05Model", "OpenArmPI05Policy", "load_pretrained", "build_empty", "make_config",
           "masked_flow_loss", "HISTORY_SLOTS", "TOKENIZER_MAX_LENGTH"]
