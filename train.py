#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from formal_training.protocol import EXPERIMENT, validate_max_updates


def parse_args():
    parser = argparse.ArgumentParser(description="Train TopoFT Stage-2 LoRA")
    parser.add_argument("--method", choices=EXPERIMENT.methods, default="topoft")
    parser.add_argument("--seed", choices=EXPERIMENT.seeds, type=int, required=True)
    parser.add_argument("--max-updates", type=int, default=EXPERIMENT.default_max_updates)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--micro-batch-size", type=int, required=True)
    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        default=4,
        help="fixed per-GPU Stage-2 rollout chunk size; execution-only",
    )
    parser.add_argument("--gpu-ids", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--allow-topology-cost-v1-resume",
        action="store_true",
        help="explicitly migrate an online v1 topology-cost checkpoint to v2",
    )
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()
    args.max_updates = validate_max_updates(args.max_updates)
    if args.eval_batch_size <= 0:
        parser.error("--eval-batch-size must be positive")
    if not 1 <= args.rollout_batch_size <= EXPERIMENT.candidates_per_condition:
        parser.error("--rollout-batch-size must be in 1..8")
    if args.checkpoint_interval <= 0 or args.eval_interval < 0 or args.num_workers < 1:
        parser.error("Use positive checkpoint interval and worker count, and eval interval >= 0")
    return args


if __name__ == "__main__":
    args = parse_args()
    from formal_training.runtime import run_training

    run_training(args)
