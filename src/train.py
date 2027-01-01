import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from .model import StoryLabDecoder


CONTEXT = 256
MICROBATCH = 4
ACCUMULATION = 4
TARGETS_PER_UPDATE = CONTEXT * MICROBATCH * ACCUMULATION
EXTENSION_END_LR = 1e-5
FRESH_PEAK_LR = 1e-4


def batch_from_windows(tokens, windows, device, length=CONTEXT):
    starts = np.asarray(windows, dtype=np.int64) * CONTEXT
    offsets = starts[:, None] + np.arange(length + 1)
    ids = torch.from_numpy(tokens[offsets].astype(np.int64)).to(device)
    return ids[:, :-1], ids[:, 1:]


class TrainingWindows:
    def __init__(self, tokens, seed):
        self.count = (len(tokens) - 1) // CONTEXT
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(self.count, generator=self.generator)
        self.cursor = 0

    def take(self, size):
        end = self.cursor + size
        if end <= self.count:
            windows = self.order[self.cursor:end]
            self.cursor = end
            return windows.numpy()

        remaining = self.order[self.cursor:]
        self.order = torch.randperm(self.count, generator=self.generator)
        self.cursor = size - len(remaining)
        return torch.cat((remaining, self.order[:self.cursor])).numpy()

    def state_dict(self):
        return {
            "order": self.order,
            "cursor": self.cursor,
            "rng": self.generator.get_state(),
        }

    def load_state_dict(self, state):
        self.order = state["order"]
        self.cursor = state["cursor"]
        self.generator.set_state(state["rng"])


@torch.inference_mode()
def score_decoder(model, tokens, device, window_limit=0):
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_targets = 0
    full_windows, tail = divmod(len(tokens) - 1, CONTEXT)
    windows = min(full_windows, window_limit) if window_limit else full_windows

    for start in range(0, windows, MICROBATCH):
        indices = np.arange(start, min(start + MICROBATCH, windows))
        x, y = batch_from_windows(tokens, indices, device)
        logits = model(x)
        total_nll += F.cross_entropy(
            logits.flatten(0, 1), y.flatten(), reduction="sum"
        ).item()
        total_targets += y.numel()

    if tail and not window_limit:
        x, y = batch_from_windows(tokens, [full_windows], device, length=tail)
        logits = model(x)
        total_nll += F.cross_entropy(
            logits.flatten(0, 1), y.flatten(), reduction="sum"
        ).item()
        total_targets += y.numel()

    model.train(was_training)
    return total_nll, total_targets


def evaluate(model, tokens, device, window_limit):
    total_nll, total_targets = score_decoder(model, tokens, device, window_limit)
    return total_nll / total_targets


def learning_rate_scale(index, total_steps):
    update = min(index + 1, total_steps)
    warmup = max(1, int(total_steps * 0.05))
    if update <= warmup:
        return update / warmup

    progress = (update - warmup) / (total_steps - warmup)
    return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2


def save_verified(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    torch.load(temporary, map_location="cpu", weights_only=True)
    temporary.replace(path)


def extension_rate_scale(index, steps, start_lr, warmup_steps=0):
    peak_lr = FRESH_PEAK_LR if warmup_steps else start_lr
    if index < warmup_steps:
        rate = start_lr + (peak_lr - start_lr) * index / warmup_steps
        return rate / start_lr

    progress = (min(index, steps - 1) - warmup_steps) / (steps - 1 - warmup_steps)
    floor = EXTENSION_END_LR / start_lr
    peak = peak_lr / start_lr
    return floor + (peak - floor) * (1 + math.cos(math.pi * progress)) / 2


def make_optimizer(model, steps, extension_lr=None, extension_warmup=0):
    matrices = [p for p in model.parameters() if p.ndim >= 2]
    scales = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": matrices, "weight_decay": 0.1},
            {"params": scales, "weight_decay": 0.0},
        ],
        lr=3e-4 if extension_lr is None else extension_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    def rate_scale(index):
        if extension_lr is None:
            return learning_rate_scale(index, steps)
        return extension_rate_scale(index, steps, extension_lr, extension_warmup)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate_scale)
    return optimizer, scheduler


def train_update(model, optimizer, scheduler, tokens, sampler, device):
    optimizer.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device=device)
    windows = sampler.take(MICROBATCH * ACCUMULATION)

    for start in range(0, len(windows), MICROBATCH):
        x, y = batch_from_windows(tokens, windows[start : start + MICROBATCH], device)
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        (loss / ACCUMULATION).backward()
        loss_sum += loss.detach()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0, error_if_nonfinite=True
    )
    optimizer.step()
    scheduler.step()

    train_loss = (loss_sum / ACCUMULATION).item()
    if not math.isfinite(train_loss):
        raise RuntimeError("Non-finite training loss.")
    return train_loss, grad_norm, int(windows[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--steps", type=int, default=5000, help="Updates in this training phase.")
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-windows", type=int, default=0)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--fresh-data", action="store_true", help="Use the separately packed fresh TinyStories split.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--extend-from", metavar="RUN", help="Continue a completed run in a new directory.")
    args = parser.parse_args()

    if args.steps < 2 or args.eval_every < 1 or args.eval_windows < 0:
        parser.error("Use at least two steps, a positive eval interval, and a nonnegative window limit.")
    if args.fresh_data and not (args.extend_from or args.resume):
        parser.error("--fresh-data requires --extend-from or --resume.")

    stop = args.steps if args.stop_after is None else args.stop_after
    if not 1 <= stop <= args.steps:
        parser.error("--stop-after must be between 1 and --steps.")

    lab = Path(os.environ["LAB"])
    data = lab / "data" / "tokens"
    checkpoint_root = (lab / "checkpoints").resolve()
    run_dir = checkpoint_root / args.run
    if run_dir.resolve().parent != checkpoint_root or run_dir.name != args.run:
        parser.error("--run must name one directory inside the checkpoint folder.")
    latest = run_dir / "latest.pt"
    if not args.resume and (latest.exists() or (run_dir / "best.pt").exists()):
        parser.error("This run already has a checkpoint. Use --resume or choose a new --run.")

    device = torch.device(args.device)
    train_path = data / "train.bin"
    validation_path = data / "validation.bin"
    config = {
        "steps": args.steps,
        "device": args.device,
        "seed": 42,
        "context": CONTEXT,
        "microbatch": MICROBATCH,
        "accumulation": ACCUMULATION,
        "eval_every": args.eval_every,
        "eval_windows": args.eval_windows,
        "tokenizer_sha256": hashlib.sha256((data / "tokenizer.json").read_bytes()).hexdigest(),
    }

    if args.fresh_data:
        fresh = lab / "data" / "fresh"
        manifest_path = fresh / "manifest.json"
        if not manifest_path.is_file():
            parser.error("Pack the fresh corpus first with scripts/prepare_data.py fresh.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        train_path = fresh / "train.bin"
        with train_path.open("rb") as packed, validation_path.open("rb") as heldout:
            fresh_data = {
                "train_sha256": hashlib.file_digest(packed, "sha256").hexdigest(),
                "validation_sha256": hashlib.file_digest(heldout, "sha256").hexdigest(),
            }
        if manifest["tokenizer_sha256"] != config["tokenizer_sha256"] or any(
            manifest[key] != value for key, value in fresh_data.items()
        ):
            parser.error("Fresh tokens, tokenizer, or validation IDs differ from the fresh manifest.")
        config["fresh_data"] = fresh_data

    train = np.memmap(train_path, dtype="<u2", mode="r")
    validation = np.memmap(validation_path, dtype="<u2", mode="r")
    state = None
    extension = None
    switch_data = False
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        extension = state["config"].get("extension")
    elif args.extend_from:
        source_dir = checkpoint_root / args.extend_from
        if (
            source_dir.resolve().parent != checkpoint_root
            or source_dir.name != args.extend_from
            or source_dir.resolve() == run_dir.resolve()
        ):
            parser.error("--extend-from must name a different run in the checkpoint folder.")
        source = source_dir / "latest.pt"
        if not source.is_file():
            parser.error(f"No source checkpoint at {source}.")
        state = torch.load(source, map_location="cpu", weights_only=True)
        source_config = state["config"]
        source_start = source_config.get("extension", {}).get("start_step", 0)
        if state["step"] != source_start + source_config["steps"]:
            parser.error("Finish the source training phase before extending it.")
        for key in ("device", "seed", "context", "microbatch", "accumulation", "tokenizer_sha256"):
            if source_config.get(key) != config[key]:
                parser.error(f"Extension settings must match the source checkpoint for {key}.")
        start_lr = state["optimizer"]["param_groups"][0]["lr"]
        if start_lr < EXTENSION_END_LR:
            parser.error("The source learning rate is below the extension floor.")
        extension = {"source": args.extend_from, "start_step": state["step"], "start_lr": start_lr}
        source_data = source_config.get("fresh_data")
        if source_data is not None and source_data != config.get("fresh_data"):
            parser.error("Use the source run's fresh data when extending it.")
        switch_data = args.fresh_data and source_data is None
        if switch_data:
            extension["warmup_steps"] = min(max(1, args.steps // 20), args.steps - 2)

    phase_start = 0
    extension_lr = None
    extension_warmup = 0
    if extension is not None:
        config["extension"] = extension
        phase_start = extension["start_step"]
        extension_lr = extension["start_lr"]
        extension_warmup = extension.get("warmup_steps", 0)
    phase_end = phase_start + args.steps
    stop += phase_start

    if args.resume and state["config"] != config:
        parser.error("Resume settings must match the saved run.")

    torch.manual_seed(config["seed"])
    sampler = TrainingWindows(train, config["seed"])
    model = StoryLabDecoder().to(device)

    optimizer, scheduler = make_optimizer(model, args.steps, extension_lr, extension_warmup)

    completed = 0
    best_loss = float("inf")
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if args.resume:
            scheduler.load_state_dict(state["scheduler"])
            best_loss = state["best_loss"]
        else:
            for group in optimizer.param_groups:
                group["lr"] = extension_lr
                group["initial_lr"] = extension_lr
        if not switch_data:
            sampler.load_state_dict(state["sampler"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "mps":
            torch.mps.set_rng_state(state["mps_rng"])
        completed = state["step"]
        if args.resume:
            print(f"Resuming after update {completed}.", flush=True)
        else:
            print(f"Extending {args.extend_from} from update {completed} through {phase_end}.", flush=True)
            if switch_data:
                print(f"Using {len(train):,} fresh packed tokens with the original validation split.", flush=True)
        del state

    if stop <= completed:
        parser.error("The stop point must be after the last completed update.")

    run_dir.mkdir(parents=True, exist_ok=True)
    model.train()
    log_dir = lab / "runs" / args.run
    with SummaryWriter(log_dir=str(log_dir), purge_step=completed + 1 if args.resume else None) as writer:
        for step in range(completed + 1, stop + 1):
            if device.type == "mps":
                torch.mps.synchronize()
            started = perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_loss, grad_norm, first_window = train_update(
                model, optimizer, scheduler, train, sampler, device
            )
            if device.type == "mps":
                torch.mps.synchronize()
            elapsed = perf_counter() - started

            rate = TARGETS_PER_UPDATE / elapsed
            writer.add_scalar("loss/train", train_loss, step)
            writer.add_scalar("train/learning_rate", lr, step)
            writer.add_scalar("train/grad_norm_before_clip", grad_norm.item(), step)
            writer.add_scalar("train/tokens_per_second", rate, step)
            writer.add_scalar("train/tokens_processed", step * TARGETS_PER_UPDATE, step)
            print(
                f"Update {step} | window {first_window} | loss {train_loss:.4f} "
                f"| lr {lr:.2e} | {rate:.0f} tokens/s",
                flush=True,
            )

            evaluated = (step - phase_start) % args.eval_every == 0 or step == phase_end
            if evaluated:
                val_loss = evaluate(model, validation, device, args.eval_windows)
                writer.add_scalar("loss/validation", val_loss, step)
                print(f"Validation loss {val_loss:.4f}", flush=True)
                if val_loss < best_loss:
                    save_verified(model.state_dict(), run_dir / "best.pt")
                    best_loss = val_loss

            if evaluated or step == stop:
                save_verified(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "sampler": sampler.state_dict(),
                        "step": step,
                        "best_loss": best_loss,
                        "cpu_rng": torch.get_rng_state(),
                        "mps_rng": torch.mps.get_rng_state() if device.type == "mps" else None,
                        "config": config,
                    },
                    latest,
                )
                print(f"Saved latest.pt after update {step}.", flush=True)


if __name__ == "__main__":
    main()
