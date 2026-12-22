from __future__ import annotations

import concurrent.futures
import json
import multiprocessing as mp
import os
import platform
import random
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist

from scripts.rlft.common.models import apply_lora_to_linear_modules
from topoft_dataset.reference_generation import load_reference_pipeline
from trellis2.modules.sparse import SparseTensor
from trellis2.rlft.training.losses import sparse_flow_matching_xt_and_target, sparse_topoft_flow_loss
from .io import load_checkpoint, save_checkpoint, sha256_file, write_json
from .noise import flow_matching_noise
from .protocol import (
    EXPERIMENT,
    LEGACY_TOPOLOGY_COST_V1_FINGERPRINT,
    gradient_accumulation,
)
from .rollout import (
    PackageData, activation_checkpointing, candidate_indices_for_rank,
    configure_activation_checkpointing, rollout_update, run_validation,
)


def normalize_shape_slat_for_training(pipeline, slat: SparseTensor) -> SparseTensor:
    normalization = getattr(pipeline, "shape_slat_normalization", None)
    if not normalization:
        return slat
    std = torch.tensor(normalization["std"], device=slat.device, dtype=slat.feats.dtype).view(
        (1,) + (1,) * (slat.feats.ndim - 2) + (-1,)
    )
    mean = torch.tensor(normalization["mean"], device=slat.device, dtype=slat.feats.dtype).view(
        (1,) + (1,) * (slat.feats.ndim - 2) + (-1,)
    )
    return slat.replace((slat.feats - mean) / std.clamp_min(1e-12))


def _distributed() -> tuple[int, int, torch.device]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    torch.cuda.set_device(local)
    return rank, world, torch.device("cuda", local)


def runtime_fingerprint(
    world: int, micro: int, accumulation: int, workers: int, rollout_batch_size: int
) -> dict:
    topology_processes = min(
        int(workers),
        EXPERIMENT.conditioning_groups_per_update
        * max(len(candidate_indices_for_rank(rank, world)) for rank in range(world)),
    )
    return {
        "gpu_model": torch.cuda.get_device_name(),
        "gpu_count": world,
        "driver": torch.cuda.driver_version() if hasattr(torch.cuda, "driver_version") else "unknown",
        "cuda": torch.version.cuda,
        "pytorch": torch.__version__,
        "python": platform.python_version(),
        "micro_batch_size": micro,
        "gradient_accumulation": accumulation,
        "dataloader_workers": workers,
        "topology_workers": workers,
        "topology_worker_backend": "persistent_spawn_process_pool",
        "topology_processes_per_rank": topology_processes,
        "topology_vertex_backend": "packaged_openmp_dsu_with_open3d_fallback",
        "topology_native_threads_per_process": max(1, int(os.environ.get("TOPOFT_NATIVE_THREADS", "1"))),
        "topology_native_max_edge_incidence": max(
            2, int(os.environ.get("TOPOFT_NATIVE_MAX_EDGE_INCIDENCE", "64"))
        ),
        "rollout_batch_size": int(rollout_batch_size),
    }


def balanced_candidate_bins(token_counts, num_bins: int, bin_size: int) -> tuple[tuple[int, ...], ...]:
    """Deterministically partition candidates into fixed-size, token-balanced micro-batches."""
    counts = tuple(int(value) for value in token_counts)
    if int(num_bins) <= 0 or int(bin_size) <= 0:
        raise ValueError("candidate bin dimensions must be positive")
    if len(counts) != int(num_bins) * int(bin_size):
        raise ValueError("candidate count must exactly fill all fixed-size bins")
    if any(value <= 0 for value in counts):
        raise ValueError("candidate token counts must be positive")
    bins = [[] for _ in range(int(num_bins))]
    loads = [0] * int(num_bins)
    for index in sorted(range(len(counts)), key=lambda item: (-counts[item], item)):
        eligible = [item for item in range(int(num_bins)) if len(bins[item]) < int(bin_size)]
        target = min(eligible, key=lambda item: (loads[item], len(bins[item]), item))
        bins[target].append(index)
        loads[target] += counts[index]
    return tuple(tuple(values) for values in bins)


def _optimizer_step(pipeline, forward, optimizer, batch, step, args, rank, world, device, accumulation):
    """Sum microbatch gradients, then undo DDP averaging and divide by 24."""
    model = pipeline.models["shape_slat_flow_model_512"]
    slats, conds, advantages = batch
    global_sample_count = torch.zeros((), device=device, dtype=torch.float64)
    candidate_bins = balanced_candidate_bins(
        [len(item[0]) for item in slats], accumulation * world, args.micro_batch_size
    )
    for micro in range(accumulation):
        indices = candidate_bins[micro * world + rank]
        tensors = [slats[index] for index in indices]
        x0 = SparseTensor.from_tensor_list(
            [item[0].to(device) for item in tensors], [item[1].to(device) for item in tensors]
        )
        x0 = normalize_shape_slat_for_training(pipeline, x0)
        cond = torch.stack([conds[index].to(device) for index in indices])
        advantage = torch.cat(
            [torch.as_tensor(advantages[index], device=device, dtype=torch.float32) for index in indices]
        )
        t, eps = flow_matching_noise(x0, indices, args.seed, step)
        xt, flow_target, _ = sparse_flow_matching_xt_and_target(x0, t, eps=eps)
        with activation_checkpointing(model, False):
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                old_pred = model(xt, t * 1000, cond).detach()
        is_last_micro = micro == accumulation - 1
        sync_context = nullcontext() if world == 1 or is_last_micro else forward.no_sync()
        with sync_context:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                numerator, sample_count, _ = sparse_topoft_flow_loss(
                    forward,
                    x0,
                    t,
                    cond,
                    advantage,
                    old_pred,
                    xt=xt,
                    flow_target=flow_target,
                    loss_mode="dual_branch",
                )
            numerator.backward()
        global_sample_count += sample_count.detach().double()
        del tensors, x0, cond, advantage, t, eps, xt, flow_target, old_pred, numerator
    if world > 1:
        dist.all_reduce(global_sample_count, op=dist.ReduceOp.SUM)
    if float(global_sample_count.item()) != float(EXPERIMENT.effective_sample_batch_size):
        raise RuntimeError(
            f"optimizer update must contain exactly 24 samples, got {global_sample_count.item()}"
        )
    gradient_scale = float(world) / float(global_sample_count.item())
    params = optimizer.param_groups[0]["params"]
    for parameter in params:
        if parameter.grad is not None:
            parameter.grad.mul_(gradient_scale)
    torch.nn.utils.clip_grad_norm_(params, float("inf"), error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def run_online(args, rank, world, device, executor, workers) -> None:
    cpu_group = dist.new_group(backend="gloo") if world > 1 else None
    accumulation = gradient_accumulation(world, args.micro_batch_size)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    data = PackageData(args.data_root, args.seed)
    pipeline = load_reference_pipeline(args.data_root, str(device))
    model = pipeline.models["shape_slat_flow_model_512"]
    matched = apply_lora_to_linear_modules(
        model,
        EXPERIMENT.lora_rank,
        EXPERIMENT.lora_alpha,
        0.0,
        ["to_q", "to_kv", "to_out", "to_qkv"],
    )
    if not matched:
        raise RuntimeError("No attention projections matched the LoRA configuration")
    checkpoint_blocks = configure_activation_checkpointing(model, True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=EXPERIMENT.learning_rate, weight_decay=EXPERIMENT.weight_decay)
    forward = (
        torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index]) if world > 1 else model
    )
    start = 0
    migration_info = None
    if args.resume:
        allowed_legacy = (LEGACY_TOPOLOGY_COST_V1_FINGERPRINT,) if args.allow_topology_cost_v1_resume else ()
        restored = load_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=None,
            expected_seed=args.seed,
            expected_method=args.method,
            expected_fingerprint=EXPERIMENT.fingerprint(),
            allowed_legacy_fingerprints=allowed_legacy,
        )
        start = int(restored["optimizer_step"])
        source_fingerprint = restored.get("experiment_definition_fingerprint")
        if source_fingerprint != EXPERIMENT.fingerprint():
            if args.output_root.resolve() == args.resume.resolve().parent:
                raise ValueError("v1-to-v2 objective migration requires a new output root")
            migration_info = {
                "source_checkpoint": str(args.resume.resolve()),
                "source_checkpoint_sha256": sha256_file(args.resume) if rank == 0 else None,
                "source_experiment_fingerprint": source_fingerprint,
                "source_topology_cost_protocol": "topoft-four-term-edge-reference-v1",
                "target_experiment_fingerprint": EXPERIMENT.fingerprint(),
                "target_topology_cost_protocol": EXPERIMENT.topology_cost_protocol,
                "migration_optimizer_step": start,
            }
    elif args.allow_topology_cost_v1_resume:
        raise ValueError("--allow-topology-cost-v1-resume requires --resume")
    if start > args.max_updates:
        raise ValueError("resume checkpoint is beyond requested max_updates")
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise ValueError("Use an empty output directory for each run or resumed segment")
    if world > 1:
        dist.barrier(device_ids=[device.index])
    if rank == 0:
        args.output_root.mkdir(parents=True, exist_ok=True)
        write_json(
            args.output_root / "run_config.json",
            {
                "method": args.method,
                "seed": args.seed,
                "requested_max_updates": args.max_updates,
                "eval_interval": args.eval_interval,
                "eval_batch_size": args.eval_batch_size,
                "rollout_batch_size": args.rollout_batch_size,
                "learning_rate": 1e-5,
                "weight_decay": 0.01,
                "mixed_precision": "bfloat16_autocast",
                "activation_checkpoint_blocks": checkpoint_blocks,
                "candidate_partition": "deterministic_token_balanced_lpt_v1",
                "topology_cost_protocol": EXPERIMENT.topology_cost_protocol,
                "debug_cost_invariants": os.environ.get("TOPOFT_DEBUG_COST_INVARIANTS", "0"),
                "objective_migration": migration_info,
                "experiment_definition_fingerprint": EXPERIMENT.fingerprint(),
                "runtime": runtime_fingerprint(
                    world, args.micro_batch_size, accumulation, args.num_workers, args.rollout_batch_size
                ),
            },
        )
    best_validation = float("inf")
    validation_path = args.output_root / "validation.jsonl"
    performance_path = args.output_root / "training_performance.jsonl"
    advantage_path = args.output_root / "advantage_statistics.jsonl"

    def save(name, step, **extra):
        save_checkpoint(
            args.output_root / name,
            model=model,
            optimizer=optimizer,
            scheduler=None,
            optimizer_step=step,
            seed=args.seed,
            method=args.method,
            experiment_fingerprint=EXPERIMENT.fingerprint(),
            requested_max_updates=args.max_updates,
            extra={"objective_migration": migration_info, **extra},
        )

    def validate(step):
        nonlocal best_validation
        metrics = run_validation(
            pipeline,
            data,
            batch_size=args.eval_batch_size,
            device=device,
            rank=rank,
            world=world,
            executor=executor,
            num_workers=workers,
            cpu_group=cpu_group,
        )
        if rank == 0:
            with validation_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"optimizer_step": step, **metrics}, sort_keys=True) + "\n")
            if metrics["regularized_topology_cost"] < best_validation:
                best_validation = metrics["regularized_topology_cost"]
                save(
                    "best_checkpoint.pt",
                    step,
                    validation=metrics,
                    selection_rule="minimum_regularized_topology_cost",
                )

    if start and args.eval_interval and start % args.eval_interval == 0:
        validate(start)
        if world > 1:
            dist.barrier(device_ids=[device.index])

    for step in range(start, args.max_updates):
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        step_started = time.perf_counter()
        rows = data.schedule.rows(step)
        slats, conds, advantages, advantage_statistics, cost_statistics = rollout_update(
            pipeline,
            data,
            rows,
            args.seed,
            rank,
            world,
            device,
            rollout_batch_size=args.rollout_batch_size,
            executor=executor,
            cpu_group=cpu_group,
        )
        torch.cuda.synchronize(device)
        rollout_seconds = time.perf_counter() - step_started
        training_started = time.perf_counter()
        _optimizer_step(
            pipeline, forward, optimizer, (slats, conds, advantages),
            step, args, rank, world, device, accumulation,
        )
        del slats, conds, advantages
        torch.cuda.synchronize(device)
        training_seconds = time.perf_counter() - training_started
        performance = torch.tensor(
            [
                rollout_seconds,
                training_seconds,
                rollout_seconds + training_seconds,
                torch.cuda.max_memory_allocated(device) / 1024**3,
                torch.cuda.max_memory_reserved(device) / 1024**3,
            ],
            device=device,
            dtype=torch.float64,
        )
        if world > 1:
            dist.all_reduce(performance, op=dist.ReduceOp.MAX)
        if rank == 0:
            record = {
                "optimizer_step": step + 1,
                "rollout_seconds_max_rank": float(performance[0].item()),
                "training_seconds_max_rank": float(performance[1].item()),
                "update_seconds_max_rank": float(performance[2].item()),
                "cuda_peak_allocated_gib_max_rank": float(performance[3].item()),
                "cuda_peak_reserved_gib_max_rank": float(performance[4].item()),
                **cost_statistics,
            }
            aggregate = advantage_statistics["aggregate"]
            record.update(
                {
                    "group_advantage_abs_max": aggregate["group_advantage_abs_max"],
                    "token_advantage_abs_max": aggregate["token_advantage_abs_max"],
                    "token_advantage_abs_p99": aggregate["token_advantage_abs_p99"],
                }
            )
            with performance_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            advantage_record = {
                "optimizer_step": step + 1,
                **advantage_statistics,
            }
            with advantage_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(advantage_record, sort_keys=True) + "\n")
            print(json.dumps({"training_performance": record}, sort_keys=True), flush=True)
        if rank == 0 and ((step + 1) % args.checkpoint_interval == 0 or step + 1 == args.max_updates):
            save(f"checkpoint_{step + 1:06d}.pt", step + 1)
        if args.eval_interval and (step + 1) % args.eval_interval == 0:
            validate(step + 1)
        if world > 1:
            dist.barrier(device_ids=[device.index])


def run_training(args) -> None:
    rank, world, device = _distributed()
    try:
        # A rank can own fewer rollout slots than its peers. Reuse its pool
        # across all updates and validation, including uneven partitions.
        local_count = len(candidate_indices_for_rank(rank, world))
        workers = min(args.num_workers, max(1, EXPERIMENT.conditioning_groups_per_update * local_count))
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as executor:
            run_online(args, rank, world, device, executor, workers)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
