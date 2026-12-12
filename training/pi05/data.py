"""Training samples for the pi0.5 OpenArm policy.

The training timeline of every episode is the recorded one with each hold of the measured state
(both arms still) cut to at most one action chunk (common.trimmed_keep_mask). Samples and action chunks are taken on that timeline,
so no 1 s chunk is pure hold for longer than the chunk itself.

Per sample: head_left (bbox drawn) and wrist_right letterboxed to 224x224, the pi0.5 prompt with
the discretised state, the proprio history (AIRoA-0 sampler: per (episode, frame) a rate from
5/8/10/12/15 Hz and 1-10 filled slots, or none with p=0.25; measured states from the recording
with their true ages), the bbox features, and a 30-step normalised action chunk whose steps past
the episode end or past a target switch are masked.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from common import (
    ACT_DIM,
    BBOX_REF,
    FPS,
    HISTORY_DROP_PROB,
    HISTORY_RATES_HZ,
    HISTORY_SEED,
    HISTORY_SLOTS,
    HORIZON,
    STATIC_MAX_FRAMES,
    Normalizer,
    bbox_features,
    draw_bbox,
    gather_history,
    sample_history_schedule,
    letterbox,
    task_instruction,
    trimmed_keep_mask,
)


def discretize_state(state_norm: np.ndarray) -> np.ndarray:
    """pi0.5 prompt state: [-1, 1] -> 256 bins (openpi PaligemmaTokenizer / LeRobot processor)."""
    return np.digitize(state_norm, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1


def build_prompt(state_norm: np.ndarray, instruction: str) -> str:
    cleaned = instruction.strip().replace("_", " ").replace("\n", " ")
    return f"Task: {cleaned}, State: {' '.join(map(str, discretize_state(state_norm)))};\nAction: "


def load_norms(cache: Path):
    stats = json.loads((cache / "stats.json").read_text())
    return (Normalizer(stats["observation.state"]["q01"], stats["observation.state"]["q99"]),
            Normalizer(stats["action"]["q01"], stats["action"]["q99"]))


class Timeline:
    """Trimmed per-episode timelines over the cached frames."""

    def __init__(self, cache: Path, episodes=None, max_static: int = STATIC_MAX_FRAMES):
        low = np.load(cache / "lowdim.npz")
        self.state, self.action, self.bbox = low["state"], low["action"], low["bbox"]
        self.ep, self.fr, self.seg_end = low["episode_index"], low["frame_index"], low["seg_end"]
        eps = np.unique(self.ep) if episodes is None else np.asarray(sorted(episodes))
        idx, start, end = [], [], []
        n_total = 0
        for e in eps:
            g = np.flatnonzero(self.ep == e)
            n_total += len(g)
            keep = trimmed_keep_mask(self.state[g], max_static) if max_static > 0 else np.ones(len(g), bool)
            kept = g[keep]
            s = sum(len(x) for x in idx)
            idx.append(kept)
            start.append(np.full(len(kept), s))
            end.append(np.full(len(kept), s + len(kept)))
        # Proprio history comes from the recording itself (every measured state, real timestamps),
        # not from the trimmed timeline: trimming only decides which frames are samples / targets.
        n = len(self.ep)
        if np.any((np.diff(self.ep) == 0) & (np.diff(self.fr) != 1)):
            raise ValueError("cache rows of an episode must be consecutive frames")
        starts = np.r_[0, np.flatnonzero(np.diff(self.ep)) + 1]
        self.row_start = np.repeat(starts, np.diff(np.r_[starts, n]))  # cache row -> first row of its episode
        self.index = np.concatenate(idx)  # timeline position -> cache row
        self.start = np.concatenate(start)  # timeline position -> first position of its episode
        self.end = np.concatenate(end)  # exclusive
        self.episodes = eps
        self.n_recorded = n_total

    def __len__(self):
        return len(self.index)


class PI05Dataset(torch.utils.data.Dataset):
    def __init__(self, cache: Path, timeline: Timeline, positions: np.ndarray, state_norm: Normalizer,
                 action_norm: Normalizer, tokenizer, max_length: int, augment: bool,
                 history_drop_prob: float = HISTORY_DROP_PROB, fixed_rate_hz: float | None = None,
                 instruction: str | None = None):
        self.cache = cache
        self.tl = timeline
        self.positions = np.asarray(positions)
        self.sn, self.an = state_norm, action_norm
        self.tok, self.max_length = tokenizer, max_length
        self.augment = augment
        self.history_drop_prob = history_drop_prob
        self.fixed_rate = fixed_rate_hz
        self.instruction = instruction or task_instruction()
        self._head = self._wrist = None

    def _arrays(self):
        if self._head is None:  # opened lazily so each worker gets its own memmap
            self._head = np.load(self.cache / "head_left.npy", mmap_mode="r")
            self._wrist = np.load(self.cache / "wrist_right.npy", mmap_mode="r")
        return self._head, self._wrist

    def __len__(self):
        return len(self.positions)

    def close(self):
        self._head = self._wrist = None

    @staticmethod
    def _shift(img, rng, pad):
        """Random translation by up to `pad` px; returns the image and the content offset (dx, dy)."""
        h, w = img.shape[:2]
        p = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        y, x = rng.integers(0, 2 * pad + 1, 2)
        return p[y:y + h, x:x + w], (pad - x, pad - y)

    def tokenize(self, prompts):
        return self.tok(prompts, max_length=self.max_length, truncation=True, padding="max_length",
                        padding_side="right", return_tensors="np")

    def item(self, j: int, rng: np.random.Generator, bbox_override=None, drop_history: bool | None = None,
             rate_hz: float | None = None):
        tl = self.tl
        i = int(tl.index[j])
        s, e = int(tl.start[j]), int(tl.end[j])
        head_arr, wrist_arr = self._arrays()
        bbox = tl.bbox[i] if bbox_override is None else np.asarray(bbox_override, np.float32)

        head = draw_bbox(np.asarray(head_arr[i]), bbox)
        wrist = np.asarray(wrist_arr[i])
        token_bbox = bbox
        if self.augment:
            head, (dx, dy) = self._shift(head, rng, 7)
            wrist, _ = self._shift(wrist, rng, 7)
            # the drawn box moved with the image; move the bbox token with it (content px -> 1280x720 px)
            sx, sy = BBOX_REF[0] / head.shape[1], BBOX_REF[1] / head.shape[0]
            token_bbox = bbox + np.array([dx * sx, dy * sy, dx * sx, dy * sy], np.float32)
            jitter = rng.uniform(0.9, 1.1, 3).astype(np.float32)
            head = np.clip(head.astype(np.float32) * jitter, 0, 255).astype(np.uint8)
            wrist = np.clip(wrist.astype(np.float32) * jitter, 0, 255).astype(np.uint8)

        steps = j + np.arange(HORIZON)
        valid = steps < e
        rows = tl.index[np.minimum(steps, e - 1)]
        valid &= tl.fr[rows] < tl.seg_end[i]  # chunk steps in the next target segment are masked
        valid &= tl.ep[rows] == tl.ep[i]

        state = self.sn.norm(tl.state[i])
        ep, fr = int(tl.ep[i]), int(tl.fr[i])
        if rate_hz is not None or self.fixed_rate is not None:  # evaluation / inference-like: all slots
            rate = float(rate_hz or self.fixed_rate)
            count = 0 if drop_history else HISTORY_SLOTS
        else:  # AIRoA-0 schedule: deterministic per (episode, frame) rate and slot count
            rate, count = sample_history_schedule(slots=HISTORY_SLOTS, rates_hz=HISTORY_RATES_HZ,
                                                  dropout=self.history_drop_prob, seed=HISTORY_SEED,
                                                  episode=ep, frame=fr)
            if drop_history:
                count = 0
        r0 = int(tl.row_start[i])
        hist, ages, hvalid = gather_history(tl.fr[r0:i] / FPS, tl.state[r0:i], fr / FPS, rate, count)
        hist = np.where(hvalid[:, None], self.sn.norm(hist), 0.0).astype(np.float32)

        return {
            "head": np.ascontiguousarray(letterbox(head).transpose(2, 0, 1)),
            "wrist": np.ascontiguousarray(letterbox(wrist).transpose(2, 0, 1)),
            "prompt": build_prompt(state, self.instruction),
            "state": state,
            "hist": hist,
            "hist_age": ages,
            "hist_mask": hvalid,
            "bbox": bbox_features(token_bbox),
            "action": self.an.norm(tl.action[rows]),
            "valid": valid,
        }

    def __getitem__(self, k):
        return self.item(int(self.positions[k]), np.random.default_rng())

    def collate(self, items):
        out = {}
        for key in items[0]:
            if key == "prompt":
                continue
            out[key] = torch.from_numpy(np.stack([it[key] for it in items]))
        enc = self.tokenize([it["prompt"] for it in items])
        out["tokens"] = torch.from_numpy(enc["input_ids"]).long()
        out["token_mask"] = torch.from_numpy(enc["attention_mask"]).bool()
        return out


def to_model_inputs(batch, device):
    """Batch dict -> (images, img_masks, tokens, masks, extra) for OpenArmPI05Model."""
    def img(x):
        return x.to(device, non_blocking=True).float().div_(127.5).sub_(1.0)  # uint8 -> [-1, 1]

    b = batch["head"].shape[0]
    ones = torch.ones(b, dtype=torch.bool, device=device)
    images = [img(batch["head"]), img(batch["wrist"])]
    extra = {k: batch[k].to(device, non_blocking=True) for k in ("hist", "hist_age", "hist_mask", "state", "bbox")}
    return (images, [ones, ones], batch["tokens"].to(device, non_blocking=True),
            batch["token_mask"].to(device, non_blocking=True), extra)


__all__ = ["Timeline", "PI05Dataset", "to_model_inputs", "build_prompt", "load_norms", "ACT_DIM", "HISTORY_SLOTS"]
