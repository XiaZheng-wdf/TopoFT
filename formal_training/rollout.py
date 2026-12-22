"""Sample Stage-2 candidates and compute CPU topology feedback."""
from __future__ import annotations

import concurrent.futures
import csv
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from trellis2.datasets.components import conditioning_rgba_to_tensor
from trellis2.rlft.rewards.topoft import compute_topoft_mesh_token_counts, compute_topoft_token_cost
from .advantages import token_advantages
from .noise import online_shape_noise
from .protocol import EXPERIMENT, online_stage2_seed, stable_seed
from .schedule import FixedSchedule


def candidate_indices_for_rank(rank: int, world: int, candidates: int = 8) -> tuple[int, ...]:
    """Execution-only candidate sharding; candidate identity remains its absolute index."""
    if world <= 0 or not 0 <= rank < world:
        raise ValueError("invalid rollout rank/world")
    return tuple(range(rank, int(candidates), world))


def candidate_chunks(indices, batch_size: int) -> tuple[tuple[int, ...], ...]:
    values = tuple(int(value) for value in indices)
    if not 1 <= int(batch_size) <= EXPERIMENT.candidates_per_condition:
        raise ValueError(f"rollout_batch_size must be in 1..{EXPERIMENT.candidates_per_condition}")
    return tuple(values[start : start + int(batch_size)] for start in range(0, len(values), int(batch_size)))


def expand_pipeline_conditioning(
    conditioning: dict[str, torch.Tensor], batch_size: int
) -> dict[str, torch.Tensor]:
    """Repeat one pipeline conditioning dict without changing its key semantics."""
    if not isinstance(conditioning, dict) or "cond" not in conditioning:
        raise TypeError("TRELLIS.2 pipeline conditioning must be a dict containing 'cond'")
    if int(batch_size) <= 0:
        raise ValueError("conditioning batch size must be positive")
    return {
        key: value.expand(int(batch_size), *value.shape[1:]).contiguous()
        for key, value in conditioning.items()
    }


def configure_activation_checkpointing(model, enabled: bool) -> int:
    """Enable TRELLIS transformer-block checkpointing without changing the model graph."""
    blocks = model.blocks
    for block in blocks:
        block.use_checkpoint = bool(enabled)
    return len(blocks)


@contextmanager
def activation_checkpointing(model, enabled: bool):
    """Temporarily change block checkpoint flags and restore their exact prior state."""
    blocks = model.blocks
    prior = [bool(block.use_checkpoint) for block in blocks]
    for block in blocks:
        block.use_checkpoint = bool(enabled)
    try:
        yield
    finally:
        for block, value in zip(blocks, prior):
            block.use_checkpoint = value


def _move_rollout_auxiliaries(pipeline, device: torch.device) -> None:
    pipeline.image_cond_model.to(device)
    pipeline.models["shape_slat_decoder"].to(device)


def _offload_rollout_auxiliaries(pipeline) -> None:
    pipeline.image_cond_model.cpu()
    pipeline.models["shape_slat_decoder"].cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class PackageData:
    def __init__(self, data_root: Path, seed: int):
        self.data_root = Path(data_root)
        self.package_root = self.data_root.parent
        schedule_path = self.data_root / "schedules" / f"seed_{seed}.csv"
        self.schedule = FixedSchedule(schedule_path, seed)
        with (self.package_root / "package_samples.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.rows = {(row["asset_id"], int(row["view_index"])): row for row in rows}

        if len(self.rows) != len(rows):
            raise ValueError("Duplicate conditioning view")
        train = {key for key, row in self.rows.items() if row["split"] == "train"}
        val = {key for key, row in self.rows.items() if row["split"] == "val"}
        if not self.schedule.unique_samples <= train or {k[0] for k in train} & {k[0] for k in val}:
            raise ValueError("Check schedule coverage and train/validation asset overlap")

    def load_condition(self, asset: str, view: int):
        row = self.rows[(asset, view)]
        with Image.open(self.package_root / row["processed_image_path"]) as loaded:
            image = conditioning_rgba_to_tensor(loaded.copy())
        stage1 = torch.load(self.package_root / row["stage1_path"], map_location="cpu", weights_only=True)
        reference = torch.load(
            self.package_root / row["reference_path"], map_location="cpu", weights_only=True
        )
        coords = stage1["coords"].to(torch.int32).contiguous()
        coords[:, 0] = 0
        if not torch.equal(coords[:, 1:], reference["coords"].to(torch.int32)[:, 1:]):
            raise ValueError("Stage-1/reference token ordering mismatch")
        return image, coords, reference


def _mesh_cost(vertices, faces, geometry_coords, coords, reference):
    counts = compute_topoft_mesh_token_counts(
        vertices,
        faces,
        coords,
        geometry_coords,
        grid_resolution=32,
        geometry_grid_resolution=512,
    )
    result = compute_topoft_token_cost(counts, reference, weights=EXPERIMENT.topology_weights)
    return counts, result


def _evaluate_candidate(vertices, faces, geometry_coords, coords, reference):
    _, result = _mesh_cost(vertices, faces, geometry_coords, coords, reference)
    return (
        result["q"],
        result["r"],
        {
            "edge_ratio": result["edge_total_ratio"],
            "edge_relative_deviation": result["edge_relative_deviation"],
            "edge_complexity_penalty": result["edge_complexity_penalty"],
        },
    )


def _evaluate_validation_candidate(vertices, faces, geometry_coords, coords, reference):
    counts, cost = _mesh_cost(vertices, faces, geometry_coords, coords, reference)
    edges, vertices_count = counts["edge_total_count"], counts["vertex_total_count"]
    return {
        "regularized_topology_cost": cost["r"],
        "edge_ratio": cost["edge_total_ratio"],
        "edge_relative_deviation": cost["edge_relative_deviation"],
        "edge_complexity_penalty": cost["edge_complexity_penalty"],
        "NME": counts["nonmanifold_edge_count"] / edges if edges else 1.0,
        "NMV": counts["nonmanifold_vertex_count"] / vertices_count if vertices_count else 1.0,
        "BND": counts["boundary_edge_count"] / edges if edges else 1.0,
        "V": vertices_count,
        "E": edges,
        "F": int(len(faces)),
    }


def _cpu_candidate_payload(
    pipeline,
    row,
    prepared,
    seed: int,
    device: torch.device,
    *,
    candidate_indices: tuple[int, ...],
    rollout_batch_size: int,
    executor: concurrent.futures.Executor,
):
    """Batch one object's candidates and queue its topology work asynchronously."""
    coords, reference, cond_one = prepared
    flow = pipeline.models["shape_slat_flow_model_512"]
    was_training = flow.training
    flow.eval()
    futures = []
    try:
        for chunk_indices in candidate_chunks(candidate_indices, rollout_batch_size):
            coords_batch, noise_batch = [], []
            for local_index, sample_index in enumerate(chunk_indices):
                candidate_coords = coords.clone()
                candidate_coords[:, 0] = local_index
                candidate_seed = online_stage2_seed(
                    seed,
                    row.step,
                    row.batch_position,
                    row.asset_id,
                    row.view_index,
                    sample_index,
                )
                noise = online_shape_noise(len(coords), flow.in_channels, candidate_seed)
                coords_batch.append(candidate_coords)
                noise_batch.append(noise)
            expanded_cond = expand_pipeline_conditioning(cond_one, len(chunk_indices))
            with torch.inference_mode():
                slat_batch = pipeline.sample_shape_slat(
                    expanded_cond,
                    flow,
                    torch.cat(coords_batch).to(device),
                    {"verbose": False},
                    noise_feats=torch.cat(noise_batch).to(device),
                )
                meshes, _ = pipeline.decode_shape_slat(slat_batch, 512)
            if len(meshes) != len(chunk_indices):
                raise RuntimeError("batched shape-SLat decoder returned an unexpected mesh count")
            for local_index, sample_index in enumerate(chunk_indices):
                sample = slat_batch[local_index]
                sample_cpu = (sample.feats.detach().cpu(), sample.coords.detach().cpu())
                mesh = meshes[local_index]
                future = executor.submit(
                    _evaluate_candidate,
                    mesh.vertices.detach().cpu().numpy(),
                    mesh.faces.detach().cpu().numpy(),
                    mesh.geometry_token_coords.detach().cpu().numpy(),
                    coords.numpy(),
                    reference,
                )
                futures.append((int(sample_index), sample_cpu, future))
                del mesh, sample
            del meshes, slat_batch, expanded_cond, coords_batch, noise_batch
    finally:
        flow.train(was_training)
    return {
        "batch_position": int(row.batch_position),
        "cond": cond_one["cond"][0].detach().cpu(),
        "pending_candidates": futures,
    }


def _resolve_candidate_payload(payload: dict) -> dict:
    """Resolve CPU topology work only after GPU rollout has queued every object."""
    candidates = []
    for sample_index, sample_cpu, future in payload["pending_candidates"]:
        q_value, cost, cost_metrics = future.result()
        candidates.append(
            {
                "sample_index": sample_index,
                "slat": sample_cpu,
                "q": q_value,
                "cost": cost,
                "cost_metrics": cost_metrics,
            }
        )
    return {
        "batch_position": payload["batch_position"],
        "cond": payload["cond"],
        "candidates": sorted(candidates, key=lambda item: item["sample_index"]),
    }


def rollout_update(
    pipeline, data, rows, seed, rank, world, device, *, rollout_batch_size: int, executor, cpu_group=None
):
    local_indices = candidate_indices_for_rank(rank, world, EXPERIMENT.candidates_per_condition)
    local_payload = []
    flow = pipeline.models["shape_slat_flow_model_512"]
    _move_rollout_auxiliaries(pipeline, device)
    try:
        with activation_checkpointing(flow, False):
            loaded = [data.load_condition(row.asset_id, row.view_index) for row in rows]
            with torch.inference_mode():
                cond_batch = pipeline.get_cond(torch.stack([item[0] for item in loaded]).to(device), 512)
            prepared = [
                (coords, reference, {key: value[index : index + 1] for key, value in cond_batch.items()})
                for index, (_, coords, reference) in enumerate(loaded)
            ]
            for row, item in zip(rows, prepared):
                local_payload.append(
                    _cpu_candidate_payload(
                        pipeline,
                        row,
                        item,
                        seed,
                        device,
                        candidate_indices=local_indices,
                        rollout_batch_size=rollout_batch_size,
                        executor=executor,
                    )
                )
            del loaded, prepared, cond_batch
            local_payload = [_resolve_candidate_payload(payload) for payload in local_payload]
    finally:
        _offload_rollout_auxiliaries(pipeline)
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_payload, group=cpu_group)
    else:
        gathered = [local_payload]
    # Every rank visits the same ordered rows, with disjoint candidate indices.
    all_slats, all_cond, all_advantages, advantage_groups, all_cost_metrics = [], [], [], [], []
    for row, *parts in zip(rows, *gathered, strict=True):
        if any(part["batch_position"] != row.batch_position for part in parts):
            raise RuntimeError("Conditioning order differs across ranks")
        candidates = sorted(
            (item for part in parts for item in part["candidates"]),
            key=lambda item: item["sample_index"],
        )
        if [item["sample_index"] for item in candidates] != list(range(EXPERIMENT.candidates_per_condition)):
            raise RuntimeError(f"Missing or duplicate candidates for {row.asset_id}")
        costs = [item["cost"] for item in candidates]
        q_values = [item["q"] for item in candidates]
        slats = [item["slat"] for item in candidates]
        advantages, diagnostics = token_advantages(q_values, costs, return_diagnostics=True)
        diagnostics.update(
            {
                "batch_position": row.batch_position,
                "asset_id": row.asset_id,
                "view_index": int(row.view_index),
            }
        )
        advantage_groups.append(diagnostics)
        all_slats.extend(slats)
        all_cond.extend([parts[0]["cond"]] * len(candidates))
        all_advantages.extend(advantages)
        all_cost_metrics.extend(item["cost_metrics"] for item in candidates)
    token_values = np.concatenate(
        [np.asarray(value, dtype=np.float64).reshape(-1) for value in all_advantages]
    )
    group_values = np.concatenate(
        [np.asarray(group["group_advantages"], dtype=np.float64) for group in advantage_groups]
    )
    absolute = np.abs(token_values)
    advantage_statistics = {
        "groups": advantage_groups,
        "aggregate": {
            "group_advantage_min": float(group_values.min()),
            "group_advantage_max": float(group_values.max()),
            "group_advantage_abs_max": float(np.abs(group_values).max()),
            "token_advantage_min": float(token_values.min()),
            "token_advantage_max": float(token_values.max()),
            "token_advantage_mean": float(token_values.mean()),
            "token_advantage_std": float(token_values.std(ddof=0)),
            "token_advantage_abs_max": float(absolute.max()),
            "token_advantage_abs_p50": float(np.quantile(absolute, 0.50)),
            "token_advantage_abs_p95": float(np.quantile(absolute, 0.95)),
            "token_advantage_abs_p99": float(np.quantile(absolute, 0.99)),
        },
    }
    cost_statistics = {
        "train_edge_ratio_mean": float(np.mean([item["edge_ratio"] for item in all_cost_metrics])),
        "train_edge_relative_deviation_mean": float(
            np.mean([item["edge_relative_deviation"] for item in all_cost_metrics])
        ),
        "train_edge_complexity_penalty_mean": float(
            np.mean([item["edge_complexity_penalty"] for item in all_cost_metrics])
        ),
    }
    return all_slats, all_cond, all_advantages, advantage_statistics, cost_statistics


def validation_indices_for_rank(sample_count: int, rank: int, world: int) -> tuple[int, ...]:
    """Deterministic, process-count-independent partition of validation rows."""
    if int(sample_count) < 0 or int(world) <= 0 or not 0 <= int(rank) < int(world):
        raise ValueError("invalid validation shard dimensions")
    return tuple(range(int(rank), int(sample_count), int(world)))


def run_validation(
    pipeline,
    data: PackageData,
    *,
    batch_size: int,
    device: torch.device,
    rank: int,
    world: int,
    executor,
    num_workers: int,
    cpu_group=None,
) -> dict:
    rows = [row for row in data.rows.values() if row["split"] == "val"]
    if len(rows) != 200:
        raise ValueError("formal validation requires exactly 200 samples")
    local_indices = validation_indices_for_rank(len(rows), rank, world)
    max_pending = 2 * num_workers
    flow = pipeline.models["shape_slat_flow_model_512"]
    was_training = flow.training
    flow.eval()
    local_records = {}
    pending = {}

    def collect_completed(*, wait_for_all: bool = False) -> None:
        if not pending:
            return
        if wait_for_all:
            done = tuple(pending)
        else:
            done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
        for future in done:
            sample_index = pending.pop(future)
            local_records[sample_index] = future.result()

    _move_rollout_auxiliaries(pipeline, device)
    try:
        with activation_checkpointing(flow, False):
            for start in range(0, len(local_indices), batch_size):
                chunk_indices = local_indices[start : start + batch_size]
                chunk = [rows[index] for index in chunk_indices]
                images, coords_list, noises, refs = [], [], [], []
                for batch_index, row in enumerate(chunk):
                    image, coords, reference = data.load_condition(row["asset_id"], int(row["view_index"]))
                    coords[:, 0] = batch_index
                    seed = stable_seed(f"validation:2027:{row['asset_id']}:{int(row['view_index'])}:0")
                    generator = torch.Generator(device="cpu").manual_seed(seed)
                    noise = torch.randn(
                        len(coords), flow.in_channels, generator=generator, dtype=torch.float32
                    )
                    images.append(image)
                    coords_list.append(coords)
                    noises.append(noise)
                    refs.append(reference)
                with torch.inference_mode():
                    cond = pipeline.get_cond(torch.stack(images).to(device), 512)
                    slat = pipeline.sample_shape_slat(
                        cond,
                        flow,
                        torch.cat(coords_list).to(device),
                        {"verbose": False},
                        noise_feats=torch.cat(noises).to(device),
                    )
                for local_index, (sample_index, row) in enumerate(zip(chunk_indices, chunk)):
                    sample = slat[local_index]
                    with torch.inference_mode():
                        meshes, _ = pipeline.decode_shape_slat(sample, 512)
                    mesh = meshes[0]
                    coords = coords_list[local_index].cpu()
                    coords[:, 0] = 0
                    future = executor.submit(
                        _evaluate_validation_candidate,
                        mesh.vertices.detach().cpu().numpy(),
                        mesh.faces.detach().cpu().numpy(),
                        mesh.geometry_token_coords.detach().cpu().numpy(),
                        coords.numpy(),
                        refs[local_index],
                    )
                    pending[future] = int(sample_index)
                    del mesh, meshes, sample
                    if len(pending) >= max_pending:
                        collect_completed()
                del images, coords_list, noises, refs, slat, cond
            collect_completed(wait_for_all=True)
    finally:
        flow.train(was_training)
        _offload_rollout_auxiliaries(pipeline)
    local_payload = sorted(local_records.items())
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_payload, group=cpu_group)
    else:
        gathered = [local_payload]
    records_by_index = {}
    for rank_payload in gathered:
        for sample_index, record in rank_payload:
            if sample_index in records_by_index:
                raise RuntimeError(f"duplicate validation sample index: {sample_index}")
            records_by_index[int(sample_index)] = record
    if set(records_by_index) != set(range(len(rows))):
        raise RuntimeError("distributed validation did not cover exactly 200 samples")
    records = [records_by_index[index] for index in range(len(rows))]
    return {key: float(np.mean([record[key] for record in records])) for key in records[0]}


