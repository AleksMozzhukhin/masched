from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class SupervisedReplayBuffer:
    domain_ids: list[str]
    domain_states: dict[str, list[np.ndarray]] = field(default_factory=dict)
    domain_targets: dict[str, list[int]] = field(default_factory=dict)
    domain_target_probs: dict[str, list[np.ndarray]] = field(default_factory=dict)
    hg_states: list[np.ndarray] = field(default_factory=list)
    hg_target_probs: list[np.ndarray] = field(default_factory=list)
    split_flags: list[bool] = field(default_factory=list)

    def __post_init__(self):
        self.domain_ids = [str(domain_id) for domain_id in self.domain_ids]
        for domain_id in self.domain_ids:
            self.domain_states.setdefault(domain_id, [])
            self.domain_targets.setdefault(domain_id, [])
            self.domain_target_probs.setdefault(domain_id, [])

    def add(
        self,
        domain_states: dict[str, Any],
        domain_targets: dict[str, int],
        domain_target_probs: dict[str, Any],
        hg_state: Any,
        hg_target_probs: Any,
        is_split: bool,
    ) -> None:
        for domain_id in self.domain_ids:
            key = str(domain_id)
            state_key = domain_id if domain_id in domain_states else self._resolve_key(domain_states, domain_id)
            target_key = domain_id if domain_id in domain_targets else self._resolve_key(domain_targets, domain_id)
            target_probs_key = domain_id if domain_id in domain_target_probs else self._resolve_key(domain_target_probs, domain_id)
            self.domain_states[key].append(
                np.asarray(domain_states[state_key], dtype=np.float32).copy()
            )
            self.domain_targets[key].append(int(domain_targets[target_key]))
            self.domain_target_probs[key].append(
                np.asarray(domain_target_probs[target_probs_key], dtype=np.float32).copy()
            )

        self.hg_states.append(np.asarray(hg_state, dtype=np.float32).copy())
        self.hg_target_probs.append(np.asarray(hg_target_probs, dtype=np.float32).copy())
        self.split_flags.append(bool(is_split))

    @staticmethod
    def _resolve_key(mapping: dict[str, Any], domain_id: str):
        for raw_key in mapping:
            if str(raw_key) == str(domain_id):
                return raw_key
        raise KeyError(f"Domain key not found: {domain_id}")

    def extend(self, other: "SupervisedReplayBuffer") -> None:
        if self.domain_ids != other.domain_ids:
            raise ValueError("Cannot merge buffers with different domain sets")

        for domain_id in self.domain_ids:
            self.domain_states[domain_id].extend(other.domain_states[domain_id])
            self.domain_targets[domain_id].extend(other.domain_targets[domain_id])
            self.domain_target_probs[domain_id].extend(other.domain_target_probs[domain_id])
        self.hg_states.extend(other.hg_states)
        self.hg_target_probs.extend(other.hg_target_probs)
        self.split_flags.extend(other.split_flags)

    def __len__(self) -> int:
        return len(self.hg_states)

    def get_domain_arrays(self, domain_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = str(domain_id)
        states = np.asarray(self.domain_states[key], dtype=np.float32)
        targets = np.asarray(self.domain_targets[key], dtype=np.int64)
        target_probs = np.asarray(self.domain_target_probs[key], dtype=np.float32)
        return states, targets, target_probs

    def get_hg_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        states = np.asarray(self.hg_states, dtype=np.float32)
        targets = np.asarray(self.hg_target_probs, dtype=np.float32)
        return states, targets

    def stats(self) -> dict[str, Any]:
        return {
            "tasks": len(self.hg_states),
            "split_tasks": int(sum(self.split_flags)),
            "non_split_tasks": int(len(self.split_flags) - sum(self.split_flags)),
            "domain_samples": {
                domain_id: len(self.domain_states[domain_id])
                for domain_id in self.domain_ids
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_ids": list(self.domain_ids),
            "domain_states": {
                domain_id: [arr.tolist() for arr in arrays]
                for domain_id, arrays in self.domain_states.items()
            },
            "domain_targets": {
                domain_id: list(targets)
                for domain_id, targets in self.domain_targets.items()
            },
            "domain_target_probs": {
                domain_id: [arr.tolist() for arr in arrays]
                for domain_id, arrays in self.domain_target_probs.items()
            },
            "hg_states": [arr.tolist() for arr in self.hg_states],
            "hg_target_probs": [arr.tolist() for arr in self.hg_target_probs],
            "split_flags": list(self.split_flags),
            "stats": self.stats(),
        }

    def save(self, path: str) -> None:
        torch.save(self.to_dict(), path)
