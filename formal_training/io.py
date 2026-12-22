from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def capture_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(path: Path, *, model, optimizer, scheduler, optimizer_step: int,
                    seed: int, method: str, experiment_fingerprint: str,
                    requested_max_updates: int, extra: dict | None = None) -> None:
    from scripts.rlft.common.models import trainable_state_dict_cpu

    payload = {
        "schema_version": 1,
        "lora_state": trainable_state_dict_cpu(model),
        "optimizer_state": optimizer.state_dict(),
        "lr_scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "optimizer_step": int(optimizer_step),
        "schedule_position": int(optimizer_step),
        "training_seed": int(seed),
        "method": str(method),
        "experiment_definition_fingerprint": experiment_fingerprint,
        "requested_max_updates": int(requested_max_updates),
        "learning_rate": 1e-5,
        "weight_decay": 0.01,
        "rng_states": capture_rng_state(),
        "extra": extra or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: Path, *, model, optimizer, scheduler, expected_seed: int,
                    expected_method: str, expected_fingerprint: str,
                    allowed_legacy_fingerprints: tuple[str, ...] = ()) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    checks = {
        "training_seed": expected_seed,
        "method": expected_method,
        "learning_rate": 1e-5,
        "weight_decay": 0.01,
    }
    for field, expected in checks.items():
        if payload.get(field) != expected:
            raise ValueError(f"resume checkpoint {field} mismatch")
    actual_fingerprint = payload.get("experiment_definition_fingerprint")
    if actual_fingerprint != expected_fingerprint and actual_fingerprint not in allowed_legacy_fingerprints:
        raise ValueError("resume checkpoint experiment_definition_fingerprint mismatch")
    expected = {name for name, param in model.named_parameters() if param.requires_grad}
    if set(payload["lora_state"]) != expected:
        raise ValueError("Checkpoint does not match the trainable LoRA parameters")
    model.load_state_dict(payload["lora_state"], strict=False)
    optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None and payload.get("lr_scheduler_state") is not None:
        scheduler.load_state_dict(payload["lr_scheduler_state"])
    restore_rng_state(payload["rng_states"])
    return payload
