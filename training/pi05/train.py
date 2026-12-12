#!/usr/bin/env python
"""Fine-tune pi0.5 (LeRobot `lerobot/pi05_base`) on the OpenArm compress-patch data.

Kept from the small flow policy: bbox drawn on head_left + a bbox token, q01/q99 normalisation
clipped to [-1, 1], masking of chunk steps past the episode end or a target switch, shift and
brightness augmentation, lower LR for the vision encoder, EMA weights for evaluation/deployment,
gradient clipping and a non-finite-step guard, fixed validation subset.
New: static holds trimmed to one chunk, AIRoA-0 style proprio memory (see model.py).

    # one GPU
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 .venv/bin/python train.py --out runs/x
    # two GPUs (DDP)
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,5 .venv/bin/torchrun --standalone --nproc-per-node=2 train.py --out runs/x
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from transformers import AutoTokenizer

from common import ACT_DIM, ARM_DIMS, ARM_JOINTS, FPS, HISTORY_DROP_PROB, HORIZON, STATIC_MAX_FRAMES, task_instruction
from data import PI05Dataset, Timeline, load_norms, to_model_inputs
from model import TOKENIZER_MAX_LENGTH, load_pretrained, masked_flow_loss

JST = 9 * 3600


def log_print(rank, *a):
    if rank == 0:
        print(*a, flush=True)


class FlowLoss(torch.nn.Module):
    """Wraps the model so DDP sees the whole loss computation as one forward."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, img_masks, tokens, masks, extra, act, valid):
        return masked_flow_loss(self.model, images, img_masks, tokens, masks, extra, act, valid)[0]


def param_groups(model, lr, lr_new, vision_mult):
    vision, new, rest = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("proprio_memory.") or n.startswith("bbox_token."):
            new.append(p)
        elif ".vision_tower." in n:
            vision.append(p)
        else:
            rest.append(p)
    return [{"params": rest, "lr": lr, "base_lr": lr},
            {"params": vision, "lr": lr * vision_mult, "base_lr": lr * vision_mult},
            {"params": new, "lr": lr_new, "base_lr": lr_new}]


def lr_factor(step, warmup, total, floor=0.1):
    if step < warmup:
        return (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))


class EMA:
    def __init__(self, params, decay):
        self.params = [p for p in params if p.requires_grad]
        self.shadow = [p.detach().clone().float() for p in self.params]
        self.decay = decay

    @torch.no_grad()
    def update(self, step):
        d = min(self.decay, (1 + step) / (10 + step))
        torch._foreach_lerp_(self.shadow, [p.detach().float() for p in self.params], 1 - d)

    @torch.no_grad()
    def swap(self):
        """Exchange live weights and EMA weights in place (call twice to restore)."""
        for p, s in zip(self.params, self.shadow):
            tmp = p.detach().clone()
            p.copy_(s)
            s.copy_(tmp)


# ---------------------------------------------------------------------------------------------
# evaluation (EMA weights, fixed subset, fixed noise)


@torch.no_grad()
def sample_chunk(model, inputs, noise):
    images, img_masks, tokens, masks, extra = inputs
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = model.sample_actions(images, img_masks, tokens, masks, states=extra, noise=noise)
    return a[:, :, :ACT_DIM].float()


@torch.no_grad()
def evaluate(model, ds: PI05Dataset, device, batch_size, an, seed=0):
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(ds)
    acc = {"flow": 0.0, "mse": 0.0, "mse_nomem": 0.0, "w": 0.0, "mem_effect": 0.0}
    gt_path, pr_path, restart_gt, restart_pr = [], [], [], []
    rr_gt, rr_pr, rr_nm = [], [], []  # the right arm restarting after >= 0.5 s still (the press)
    right = ARM_JOINTS["right"]
    for b0 in range(0, n, batch_size):
        js = ds.positions[b0:b0 + batch_size]
        items = [ds.item(int(j), rng, drop_history=False, rate_hz=10.0) for j in js]
        batch = ds.collate(items)
        inputs = to_model_inputs(batch, device)
        act = batch["action"].to(device)
        valid = batch["valid"].to(device)
        b = act.shape[0]
        noise = torch.randn(b, HORIZON, model.config.max_action_dim, device=device, generator=g)
        # deterministic t ~ Beta(1.5, 1) (inverse CDF u^(1/1.5)), same scale/offset as training
        t = torch.rand(b, device=device, generator=g) ** (1 / 1.5) * 0.999 + 0.001
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fl, _ = masked_flow_loss(model, *inputs, act, valid, noise=noise, time=t)
        pred = sample_chunk(model, inputs, noise)
        m = valid.float()[..., None]
        w = float(m.sum())
        acc["flow"] += float(fl) * w
        acc["mse"] += float((((pred - act) ** 2) * m).sum() / ACT_DIM)
        nomem = dict(inputs[4])
        nomem["hist_mask"] = torch.zeros_like(nomem["hist_mask"])
        nomem["hist"] = torch.zeros_like(nomem["hist"])
        nomem["hist_age"] = torch.zeros_like(nomem["hist_age"])
        pred_nm = sample_chunk(model, inputs[:4] + (nomem,), noise)
        acc["mse_nomem"] += float((((pred_nm - act) ** 2) * m).sum() / ACT_DIM)
        # how much the memory changes the chunk (normalised units, valid steps)
        acc["mem_effect"] += float(((pred - pred_nm).abs() * m).sum() / ACT_DIM)
        acc["w"] += w
        pn = an.unnorm(pred_nm.cpu().numpy())
        # motion in radians: path length of the arm joints over the valid part of the chunk
        pa = an.unnorm(pred.cpu().numpy())[:, :, ARM_DIMS]
        ga = an.unnorm(act.cpu().numpy())[:, :, ARM_DIMS]
        vm = valid.cpu().numpy()
        for k in range(b):
            L = int(vm[k].sum())
            if L < 2:
                continue
            gp = np.abs(np.diff(ga[k, :L], axis=0)).sum()
            pp = np.abs(np.diff(pa[k, :L], axis=0)).sum()
            gt_path.append(gp)
            pr_path.append(pp)
            hist = batch["hist"][k].numpy()
            hm = batch["hist_mask"][k].numpy()
            # "restart" frames: the last 0.5 s of history is still, the demonstration moves on
            recent = hist[:5][hm[:5]]
            if len(recent) >= 5:
                now_state = ds.sn.unnorm(batch["state"][k].numpy())
                past = ds.sn.unnorm(recent)
                still = np.abs(past[:, ARM_DIMS] - now_state[ARM_DIMS]).max() < 0.01
                if still and gp > 0.1:
                    restart_gt.append(gp)
                    restart_pr.append(pp)
                r_still = np.abs(past[:, right] - now_state[right]).max() < 0.01
                r_gt = np.abs(np.diff(an.unnorm(act[k, :L].cpu().numpy())[:, right], axis=0)).sum()
                if r_still and r_gt > 0.05:
                    rr_gt.append(r_gt)
                    rr_pr.append(np.abs(np.diff(an.unnorm(pred[k, :L].cpu().numpy())[:, right], axis=0)).sum())
                    rr_nm.append(np.abs(np.diff(pn[k, :L][:, right], axis=0)).sum())
    out = {
        "val_flow_loss": acc["flow"] / max(acc["w"], 1),
        "val_chunk_mse": acc["mse"] / max(acc["w"], 1),
        "val_chunk_mse_nomem": acc["mse_nomem"] / max(acc["w"], 1),
        "motion_ratio": float(np.sum(pr_path) / max(np.sum(gt_path), 1e-6)),
        "restart_frames": len(restart_gt),
        "restart_motion_ratio": float(np.sum(restart_pr) / max(np.sum(restart_gt), 1e-6)) if restart_gt else float("nan"),
        "mem_effect": acc["mem_effect"] / max(acc["w"], 1),
        "memory_scale": model.proprio_memory.scale(),
        "right_restart_frames": len(rr_gt),
        "right_restart_ratio": float(np.sum(rr_pr) / np.sum(rr_gt)) if rr_gt else float("nan"),
        "right_restart_ratio_nomem": float(np.sum(rr_nm) / np.sum(rr_gt)) if rr_gt else float("nan"),
    }
    out.update(bbox_response(model, ds, device, batch_size))
    model.train()
    return out


@torch.no_grad()
def bbox_response(model, ds: PI05Dataset, device, batch_size, n=96):
    """Swap the bbox (drawn + token) for one from another frame; mean |Δ chunk| in normalised
    units with shared noise, split by how far the box moved."""
    rng = np.random.default_rng(1)
    sel = rng.choice(len(ds), size=min(n, len(ds)), replace=False)
    other = rng.permutation(sel)
    resp, shift = [], []
    g = torch.Generator(device=device).manual_seed(1)
    for b0 in range(0, len(sel), batch_size):
        js = ds.positions[sel[b0:b0 + batch_size]]
        jo = ds.positions[other[b0:b0 + batch_size]]
        r = np.random.default_rng(0)
        a = ds.collate([ds.item(int(j), r, drop_history=False, rate_hz=10.0) for j in js])
        b = ds.collate([ds.item(int(j), r, drop_history=False, rate_hz=10.0, bbox_override=ds.tl.bbox[ds.tl.index[int(o)]])
                        for j, o in zip(js, jo)])
        noise = torch.randn(len(js), HORIZON, model.config.max_action_dim, device=device, generator=g)
        pa = sample_chunk(model, to_model_inputs(a, device), noise)
        pb = sample_chunk(model, to_model_inputs(b, device), noise)
        resp.extend((pa - pb).abs().mean((1, 2)).cpu().numpy().tolist())
        shift.extend(np.linalg.norm(a["bbox"][:, :2].numpy() - b["bbox"][:, :2].numpy(), axis=1).tolist())
    resp, shift = np.asarray(resp), np.asarray(shift)
    far = shift > 0.05
    return {"bbox_resp_far": float(resp[far].mean()) if far.any() else float("nan"),
            "bbox_resp_near": float(resp[~far].mean()) if (~far).any() else float("nan")}


# ---------------------------------------------------------------------------------------------


def save_inference(model, ema, cfg, out_dir: Path, sn, an, meta):
    """EMA weights in bf16 safetensors + everything the robot needs to run the policy."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ema.swap()
    try:
        sd = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in model.state_dict().items()}
    finally:
        ema.swap()
    save_file(sd, str(out_dir / "model.safetensors"))
    cfg._save_pretrained(out_dir)  # config.json (PI05Config), so the robot needs no HF download
    meta["tokenizer"].save_pretrained(out_dir / "tokenizer")
    meta = {k: v for k, v in meta.items() if k != "tokenizer"}
    (out_dir / "policy_config.json").write_text(json.dumps({
        "base": meta["base"], "chunk_size": cfg.chunk_size, "tokenizer_max_length": cfg.tokenizer_max_length,
        "state_norm": sn.to_json(), "action_norm": an.to_json(), **meta}, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("~/openarm-datasets/pi05-cache"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", default="lerobot/pi05_base")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32, help="global batch size")
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--lr_new", type=float, default=1e-4)
    p.add_argument("--vision_lr_mult", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--eval_stride", type=int, default=8)
    p.add_argument("--val_episodes", default="0,5,27,30")
    p.add_argument("--max_static", type=int, default=STATIC_MAX_FRAMES)
    p.add_argument("--history_drop", type=float, default=HISTORY_DROP_PROB)
    p.add_argument("--no_grad_ckpt", action="store_true")
    p.add_argument("--find_unused", action="store_true", help="DDP find_unused_parameters")
    p.add_argument("--no_bf16_grad_comm", dest="bf16_grad_comm", action="store_false",
                   help="all-reduce gradients in fp32 instead of bf16 (DDP)")
    p.add_argument("--max_steps_run", type=int, default=0, help="stop after this many steps (smoke tests)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        # Rank 0 evaluates and writes ~8 GB checkpoints to NFS while the others wait at a barrier.
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    device = torch.device("cuda")
    torch.manual_seed(a.seed + rank)
    np.random.seed(a.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if a.batch % world:
        raise SystemExit("--batch must be divisible by the number of GPUs")
    per_rank = a.batch // world

    cache = a.cache.expanduser()
    out = a.out
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))
    sn, an = load_norms(cache)
    val_eps = [int(e) for e in a.val_episodes.split(",")] if a.val_episodes else []
    low = np.load(cache / "lowdim.npz")
    all_eps = np.unique(low["episode_index"])
    train_eps = [int(e) for e in all_eps if e not in val_eps]
    tl_tr = Timeline(cache, train_eps, a.max_static)
    tok = AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")
    tr = PI05Dataset(cache, tl_tr, np.arange(len(tl_tr)), sn, an, tok, TOKENIZER_MAX_LENGTH, augment=True,
                     history_drop_prob=a.history_drop)
    va = None
    if val_eps:
        tl_va = Timeline(cache, val_eps, a.max_static)
        va = PI05Dataset(cache, tl_va, np.arange(0, len(tl_va), a.eval_stride), sn, an, tok, TOKENIZER_MAX_LENGTH,
                         augment=False, history_drop_prob=0.0, fixed_rate_hz=10.0)
    log_print(rank, f"train frames {len(tl_tr)} (recorded {tl_tr.n_recorded}, {tl_tr.n_recorded - len(tl_tr)} trimmed), "
                    f"val eval frames {len(va) if va else 0}, world {world}, per-GPU batch {per_rank}")

    sampler = torch.utils.data.RandomSampler(tr, replacement=True, num_samples=a.steps * per_rank + per_rank,
                                             generator=torch.Generator().manual_seed(a.seed + 1000 * rank))
    loader = torch.utils.data.DataLoader(tr, per_rank, sampler=sampler, num_workers=a.workers, pin_memory=True,
                                         drop_last=True, persistent_workers=True, prefetch_factor=4,
                                         collate_fn=tr.collate)

    policy, cfg, ref_rms = load_pretrained(a.base, device="cuda", gradient_checkpointing=not a.no_grad_ckpt)
    model = policy.model
    model.train()
    log_print(rank, f"bbox and memory token scale: language-token RMS {ref_rms:.3f} -> start at {0.1 * ref_rms:.3f}")
    n_new = sum(p.numel() for m in model.extra_modules() for p in m.parameters())
    log_print(rank, f"params {sum(p.numel() for p in model.parameters()) / 1e9:.3f}B (new {n_new / 1e6:.1f}M)")
    train_model = FlowLoss(model)
    # Parameters that never receive a gradient (lm heads, the last VLM layer's prefix-only output
    # path) are frozen so DDP does not need find_unused_parameters and AdamW skips them.
    probe = tr.collate([tr[k] for k in (len(tr) // 3, len(tr) // 2)])  # mid-episode: with history
    with torch.autocast("cuda", dtype=torch.bfloat16):
        train_model(*to_model_inputs(probe, device), probe["action"].to(device), probe["valid"].to(device)).backward()
    frozen = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    tr.close()  # the probe opened the memmaps in the parent; each DataLoader worker reopens its own
    for n, p in model.named_parameters():
        p.grad = None
        if n in frozen:
            p.requires_grad_(False)
    log_print(rank, f"frozen (no gradient path): {len(frozen)} tensors, e.g. {frozen[:3]}")
    if ddp:
        train_model = torch.nn.parallel.DistributedDataParallel(train_model, device_ids=[torch.cuda.current_device()],
                                                                 find_unused_parameters=a.find_unused,
                                                                 gradient_as_bucket_view=True)
        if a.bf16_grad_comm:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
            train_model.register_comm_hook(None, default_hooks.bf16_compress_hook)
    groups = param_groups(model, a.lr, a.lr_new, a.vision_lr_mult)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, fused=True)
    ema = EMA(model.parameters(), a.ema)

    def loss_fn(batch):
        inputs = to_model_inputs(batch, device)
        act = batch["action"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return train_model(*inputs, act, valid)

    log = (out / "log.jsonl").open("a") if rank == 0 else None
    t0 = time.time()
    skipped = 0
    import lerobot
    import transformers
    meta = {"base": a.base, "instruction": task_instruction(), "cameras": ["head_left", "wrist_right"],
            "fps": FPS, "horizon": HORIZON, "max_static": a.max_static,
            "memory_output": model.proprio_memory.output, "memory_features": model.proprio_memory.features,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "lerobot": lerobot.__version__}}
    for step, batch in enumerate(loader, 1):
        f = lr_factor(step - 1, a.warmup, a.steps)
        for gr in opt.param_groups:
            gr["lr"] = gr["base_lr"] * f
        loss = loss_fn(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        ok = torch.isfinite(loss) & torch.isfinite(gn)
        if ddp:
            ok = ok.float()
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            ok = ok.bool()
        if bool(ok):
            opt.step()
            ema.update(step)
        else:
            skipped += 1
            opt.zero_grad(set_to_none=True)
            log_print(rank, f"step {step}: non-finite loss/grad, skipped ({skipped})")
            if skipped > 50:
                raise RuntimeError(f"too many non-finite steps ({skipped}) at step {step}")
        if step % 50 == 0 and rank == 0:
            el = time.time() - t0
            rec = {"step": step, "loss": float(loss), "grad_norm": float(gn), "lr": opt.param_groups[0]["lr"],
                   "skipped": skipped, "sec_per_step": el / step, "mem_gb": torch.cuda.max_memory_allocated() / 2**30,
                   "eta_jst": time.strftime("%m-%d %H:%M", time.gmtime(time.time() + JST + el / step * (a.steps - step)))}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        do_eval = va is not None and (step % a.eval_every == 0 or step == a.steps)
        do_save = step % a.save_every == 0 or step == a.steps
        if (do_eval or do_save) and rank == 0:
            if do_eval:
                ema.swap()
                try:
                    rec = {"step": step, "type": "eval", **evaluate(model, va, device, per_rank, an)}
                finally:
                    ema.swap()
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if do_save:
                save_inference(model, ema, cfg, out / f"step{step}", sn, an, {**meta, "step": step, "tokenizer": tok})
                print(f"saved {out / f'step{step}'}", flush=True)
        if ddp and (do_eval or do_save):
            dist.barrier()
        if step >= a.steps or (a.max_steps_run and step >= a.max_steps_run):
            break
    if rank == 0:
        print("done", flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
