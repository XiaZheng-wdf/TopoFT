from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .protocol import EXPERIMENT, online_stage2_seed, validate_max_updates


@dataclass(frozen=True)
class Conditioning:
    step: int
    batch_position: int
    asset_id: str
    view_index: int


class FixedSchedule:
    def __init__(self, path: Path, expected_seed: int):
        grouped: dict[int, list[Conditioning]] = defaultdict(list)
        with Path(path).open(newline="", encoding="utf-8") as handle:
            for raw in csv.DictReader(handle):
                seed = int(raw["training_seed"])
                if seed != expected_seed:
                    raise ValueError(f"schedule seed {seed} != requested seed {expected_seed}")
                row = Conditioning(int(raw["optimizer_step"]), int(raw["batch_position"]),
                                   str(raw["asset_id"]), int(raw["view_index"]))
                grouped[row.step].append(row)
        expected_steps = set(range(EXPERIMENT.schedule_updates))
        if set(grouped) != expected_steps:
            raise ValueError("schedule must cover exactly optimizer steps 0..4799")
        self.seed = expected_seed
        self.path = Path(path)
        self._steps = {}
        for step, rows in grouped.items():
            ordered = tuple(sorted(rows, key=lambda row: row.batch_position))
            if [row.batch_position for row in ordered] != [0, 1, 2]:
                raise ValueError(f"step {step} does not contain exactly batch positions 0,1,2")
            self._steps[step] = ordered

    def rows(self, step: int) -> tuple[Conditioning, ...]:
        return self._steps[int(step)]

    def prefix(self, max_updates: int):
        for step in range(validate_max_updates(max_updates)):
            yield self.rows(step)

    def candidate_seed(self, row: Conditioning, sample_index: int) -> int:
        return online_stage2_seed(self.seed, row.step, row.batch_position, row.asset_id,
                                  row.view_index, sample_index)

    @property
    def unique_samples(self) -> set[tuple[str, int]]:
        return {(r.asset_id, r.view_index) for rows in self._steps.values() for r in rows}
