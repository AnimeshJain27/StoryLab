"""Measure sustained MPS training throughput without validation or checkpoints."""

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from .model import StoryLabDecoder
from .train import TARGETS_PER_UPDATE, TrainingWindows, make_optimizer, train_update


def read_system_value(*command):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else ""


def window_rate(rows):
    updates = sum(row["updates"] for row in rows)
    seconds = sum(row["seconds"] for row in rows)
    return updates * TARGETS_PER_UPDATE / seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Run one short timing interval.")
    args = parser.parse_args()

    lab = Path(os.environ["LAB"])
    device = torch.device("mps")
    tokens = np.memmap(lab / "data" / "tokens" / "train.bin", dtype="<u2", mode="r")

    torch.manual_seed(42)
    sampler = TrainingWindows(tokens, seed=42)
    model = StoryLabDecoder().to(device).train()
    optimizer, scheduler = make_optimizer(model, steps=5000)

    print("Warming up for three updates...", flush=True)
    for _ in range(3):
        train_update(model, optimizer, scheduler, tokens, sampler, device)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    prefix = "thermal-smoke" if args.smoke_test else "thermal"
    path = lab / "runs" / f"{prefix}-{stamp}.csv"
    fields = (
        "interval", "seconds", "updates", "tokens_per_second", "ms_per_update",
        "process_rss_kib", "memory_pressure_level", "swap",
    )
    interval_seconds = 2 if args.smoke_test else 60
    max_intervals = 1 if args.smoke_test else 45
    rows = []

    with path.open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        output.flush()
        print(f"Writing timing data to {path}", flush=True)

        for interval in range(1, max_intervals + 1):
            torch.mps.synchronize()
            started = perf_counter()
            updates = 0

            while perf_counter() - started < interval_seconds:
                train_update(model, optimizer, scheduler, tokens, sampler, device)
                updates += 1

            torch.mps.synchronize()
            seconds = perf_counter() - started
            row = {
                "interval": interval,
                "seconds": seconds,
                "updates": updates,
                "tokens_per_second": updates * TARGETS_PER_UPDATE / seconds,
                "ms_per_update": 1000 * seconds / updates,
                "process_rss_kib": read_system_value("ps", "-o", "rss=", "-p", str(os.getpid())),
                "memory_pressure_level": read_system_value(
                    "sysctl", "-n", "kern.memorystatus_vm_pressure_level"
                ),
                "swap": read_system_value("sysctl", "-n", "vm.swapusage"),
            }
            rows.append(row)
            writer.writerow(row)
            output.flush()
            label = "Smoke test" if args.smoke_test else f"Minute {interval:2d}"
            print(
                f"{label} | {updates} updates | "
                f"{row['tokens_per_second']:.0f} tokens/s | {row['ms_per_update']:.0f} ms/update",
                flush=True,
            )

            if interval == 35:
                late_a = window_rate(rows[25:30])
                late_b = window_rate(rows[30:35])
                if late_b >= 0.95 * late_a:
                    break
                print("Late throughput fell by more than 5%. Extending by 10 minutes.", flush=True)

    if not args.smoke_test:
        early = window_rate(rows[:5])
        late_a = window_rate(rows[25:30])
        late_b = window_rate(rows[30:35])
        print(f"Early (0–5 min): {early:.0f} tokens/s")
        print(f"Late A (25–30 min): {late_a:.0f} tokens/s")
        print(f"Late B (30–35 min): {late_b:.0f} tokens/s")

        if len(rows) > 35:
            late_a = window_rate(rows[35:40])
            late_b = window_rate(rows[40:45])
            print(f"Extension (35–40 min): {late_a:.0f} tokens/s")
            print(f"Extension (40–45 min): {late_b:.0f} tokens/s")

        if late_b < 0.95 * late_a:
            print("Throughput was still falling at the end.")
        else:
            sustained = min(late_a, late_b)
            change = 100 * (sustained / early - 1)
            print(f"Sustained: {sustained:.0f} tokens/s | change from early: {change:+.1f}%")

    print(f"CSV: {path}")


if __name__ == "__main__":
    main()
