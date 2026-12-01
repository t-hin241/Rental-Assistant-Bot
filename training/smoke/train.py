"""Smoke job: checks the Kaggle pipeline end to end in a few GPU minutes.

setup -> fp16 training loop on random data -> checkpoint pushed to a private HF
Hub repo every `--save-every` steps -> `should_stop()` honoured -> a second
run resumes at the pushed step. No real model or data: it only validates the
plumbing that Stage 5 and Stage 7 rely on.

CPU debug (no Hub):  python -m training.smoke.train --steps 20 --save-every 10
Kaggle:              python -m training.smoke.train --hub-repo <user>/ra-smoke --revision run-1
Interrupt + resume:  add --stop-at-step 50, then rerun the same command with --resume
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from shared.checkpoint import CheckpointState, push_checkpoint, resume_from_hub, should_stop
from training.common.runtime import load_run_env, outputs_dir, seed_everything

STATE_FILE = "trainer_state.pt"


def build(device: torch.device) -> tuple[nn.Module, torch.optim.Optimizer]:
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 4)).to(device)
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3)


def save(folder: Path, model, optim, scaler, step: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "optim": optim.state_dict(), "scaler": scaler.state_dict()},
        folder / STATE_FILE,
    )
    CheckpointState(global_step=step).write(folder)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--hub-repo", default=None, help="private HF repo for checkpoints")
    p.add_argument("--revision", default=None, help="branch per run, e.g. run-2026-12-01")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-at-step", type=int, default=None, help="simulate an interruption")
    args = p.parse_args(argv)

    load_run_env()
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"  # Kaggle GPUs: fp16, never bf16
    model, optim = build(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    work = outputs_dir() / "smoke"
    ckpt_dir = work / "checkpoint"

    step = 0
    if args.resume and args.hub_repo:
        resumed = resume_from_hub(args.hub_repo, work / "resume", args.revision)
        if resumed is not None:
            folder, state = resumed
            blob = torch.load(folder / STATE_FILE, map_location=device, weights_only=True)
            model.load_state_dict(blob["model"])
            optim.load_state_dict(blob["optim"])
            scaler.load_state_dict(blob["scaler"])
            step = state.global_step
            print(f"[smoke] resumed at step {step}")

    started = time.time()
    loss_value = float("nan")
    stopped_by = "done"
    gen = torch.Generator(device="cpu").manual_seed(1234 + step)
    while step < args.steps:
        x = torch.randn(args.batch_size, 32, generator=gen).to(device)
        y = (x[:, :4].argmax(dim=1)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
            loss = nn.functional.cross_entropy(model(x), y)
        optim.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optim)
        scaler.update()
        step += 1
        loss_value = loss.item()

        interrupted = args.stop_at_step is not None and step >= args.stop_at_step
        deadline = should_stop()
        if step % args.save_every == 0 or interrupted or deadline or step == args.steps:
            save(ckpt_dir, model, optim, scaler, step)
            if args.hub_repo:
                push_checkpoint(ckpt_dir, args.hub_repo, args.revision)
            print(f"[smoke] step {step} loss {loss_value:.4f} saved")
        if interrupted or deadline:
            stopped_by = "deadline" if deadline else "stop_at_step"
            break

    result = {
        "final_step": step,
        "target_steps": args.steps,
        "stopped_by": stopped_by,
        "loss": loss_value,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "wall_seconds": round(time.time() - started, 1),
    }
    (work / "smoke_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[smoke] {json.dumps(result)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
