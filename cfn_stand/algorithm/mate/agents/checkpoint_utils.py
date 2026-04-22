from __future__ import annotations

import os
from typing import Any

import torch


INDEPENDENT_PPO_POLICY_FILENAME = "policy.pt"
INDEPENDENT_PPO_CHECKPOINT_FORMAT = "independent_ppo_v2"


def _state_dict_to_cpu(module) -> dict[str, torch.Tensor] | None:
    if module is None:
        return None
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}


def build_independent_ppo_checkpoint_payload(
    *,
    hg_actor=None,
    hg_critic=None,
    domain_actors: dict[Any, Any] | None = None,
    domain_critics: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    return {
        "checkpoint_format": INDEPENDENT_PPO_CHECKPOINT_FORMAT,
        "hg_actor": _state_dict_to_cpu(hg_actor),
        "hg_critic": _state_dict_to_cpu(hg_critic),
        "domain_actors": {
            str(domain_id): _state_dict_to_cpu(actor)
            for domain_id, actor in (domain_actors or {}).items()
        },
        "domain_critics": {
            str(domain_id): _state_dict_to_cpu(critic)
            for domain_id, critic in (domain_critics or {}).items()
        },
    }


def load_independent_ppo_policy_payload(
    model_dir: str,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any] | None:
    payload_path = os.path.join(model_dir, INDEPENDENT_PPO_POLICY_FILENAME)
    if not os.path.exists(payload_path):
        return None
    payload = torch.load(payload_path, map_location=map_location)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid PPO payload type in {payload_path}: expected dict")
    return payload
