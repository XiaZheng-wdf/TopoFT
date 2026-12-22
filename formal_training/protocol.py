from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any


LEGACY_TOPOLOGY_COST_V1_FINGERPRINT = "a2e9fe3e45e1dff328c0766aacb78d800d2d9a0bb31a4137a2053552a760a36b"


@dataclass(frozen=True)
class ExperimentDefinition:
    schema_version: int = 2
    methods: tuple[str, ...] = ("topoft",)
    seeds: tuple[int, ...] = (42, 123, 2027)
    schedule_updates: int = 4800
    default_max_updates: int = 3500
    candidates_per_condition: int = 8
    conditioning_groups_per_update: int = 3
    effective_sample_batch_size: int = 24
    optimizer: str = "AdamW"
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    lora_rank: int = 64
    lora_alpha: int = 128
    min_cost_variance: float = 1e-12
    advantage_epsilon: float = 1e-12
    group_std_unbiased: bool = False
    topology_weights: tuple[float, ...] = (0.3, 0.2, 0.5, 0.1)
    topology_cost_protocol: str = "topoft-four-term-edge-absolute-reference-v2"
    attribution_protocol: str = "topoft-ovoxel-parent-endpoint-half-v1-float32"
    dual_branch_protocol: str = "anchored-dual-branch-per-optimizer-update-v1"
    # Retained for checkpoint fingerprint compatibility.
    dso_protocol: str = "dso-dro-per-training-seed-global-median-v2"
    online_noise_protocol: str = "online-stage2-pcg64-v2"
    flow_training_noise_protocol: str = "flow-training-candidate-v2"

    def validate(self) -> None:
        if self.effective_sample_batch_size != self.candidates_per_condition * self.conditioning_groups_per_update:
            raise ValueError("effective sample batch must equal K times groups per update")
        if self.default_max_updates not in range(1, self.schedule_updates + 1):
            raise ValueError("default max updates is outside schedule coverage")
        if self.learning_rate != 1e-5 or self.weight_decay != 0.01:
            raise ValueError("formal AdamW hyperparameters changed")

    def payload(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    def fingerprint(self) -> str:
        raw = json.dumps(self.payload(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()


EXPERIMENT = ExperimentDefinition()


def stable_seed(namespace: str) -> int:
    return int.from_bytes(hashlib.sha256(namespace.encode("utf-8")).digest()[:8], "big") % (2**63 - 1)


def online_stage2_namespace(seed: int, step: int, batch_position: int, asset_id: str,
                            view_index: int, sample_index: int) -> str:
    if seed not in EXPERIMENT.seeds:
        raise ValueError(f"unsupported training seed: {seed}")
    if not 0 <= step < EXPERIMENT.schedule_updates:
        raise ValueError("optimizer step is outside schedule coverage")
    if not 0 <= batch_position < EXPERIMENT.conditioning_groups_per_update:
        raise ValueError("batch_position must be 0, 1, or 2")
    if not 0 <= sample_index < EXPERIMENT.candidates_per_condition:
        raise ValueError("sample_index must be in 0..7")
    return f"{EXPERIMENT.online_noise_protocol}:{seed}:{step}:{batch_position}:{asset_id}:{int(view_index)}:{sample_index}"


def online_stage2_seed(seed: int, step: int, batch_position: int, asset_id: str,
                       view_index: int, sample_index: int) -> int:
    return stable_seed(online_stage2_namespace(
        seed, step, batch_position, asset_id, view_index, sample_index
    ))


def flow_training_seed(training_seed: int, step: int, sample_slot: int) -> int:
    if training_seed not in EXPERIMENT.seeds:
        raise ValueError(f"unsupported training seed: {training_seed}")
    if not 0 <= int(step) < EXPERIMENT.schedule_updates:
        raise ValueError("optimizer step is outside schedule coverage")
    batch = EXPERIMENT.effective_sample_batch_size
    if not 0 <= sample_slot < batch:
        raise ValueError("sample_slot must be a global candidate index within the update")
    # Unique even in the low 32 bits for all supported runs, steps and slots.
    return (training_seed * EXPERIMENT.schedule_updates + step) * batch + sample_slot



def gradient_accumulation(world_size: int, micro_batch_size: int) -> int:
    denominator = int(world_size) * int(micro_batch_size)
    if denominator <= 0 or EXPERIMENT.effective_sample_batch_size % denominator:
        raise ValueError(
            f"world_size * micro_batch_size must exactly divide {EXPERIMENT.effective_sample_batch_size}"
        )
    return EXPERIMENT.effective_sample_batch_size // denominator


def validate_max_updates(value: int) -> int:
    value = int(value)
    if not 1 <= value <= EXPERIMENT.schedule_updates:
        raise ValueError(f"max_updates must be in 1..{EXPERIMENT.schedule_updates}")
    return value
