from __future__ import annotations

import os
from typing import Any

import torch


INDEPENDENT_PPO_POLICY_FILENAME = "policy.pt"
INDEPENDENT_PPO_CHECKPOINT_FORMAT = "independent_ppo_v2"
LEGACY_HG_ONLY_CHECKPOINT_FORMAT = "legacy_hg_only_v1"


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
    policy_architecture: str = "mlp",
    message_iterations: int | None = None,
) -> dict[str, Any]:
    return {
        "checkpoint_format": INDEPENDENT_PPO_CHECKPOINT_FORMAT,
        "policy_architecture": str(policy_architecture),
        "message_iterations": message_iterations,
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
    if os.path.exists(payload_path):
        payload = torch.load(payload_path, map_location=map_location)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid PPO payload type in {payload_path}: expected dict")
        return payload

    legacy_actor_path = os.path.join(model_dir, "actor.pt")
    legacy_critic_path = os.path.join(model_dir, "critic.pt")
    if not os.path.exists(legacy_actor_path):
        return None

    hg_actor = torch.load(legacy_actor_path, map_location=map_location)
    hg_critic = torch.load(legacy_critic_path, map_location=map_location) if os.path.exists(legacy_critic_path) else None
    if not isinstance(hg_actor, dict):
        raise ValueError(f"Invalid legacy PPO actor payload type in {legacy_actor_path}: expected state_dict")
    if hg_critic is not None and not isinstance(hg_critic, dict):
        raise ValueError(f"Invalid legacy PPO critic payload type in {legacy_critic_path}: expected state_dict")

    return {
        "checkpoint_format": LEGACY_HG_ONLY_CHECKPOINT_FORMAT,
        "hg_actor": hg_actor,
        "hg_critic": hg_critic,
        "domain_actors": {},
        "domain_critics": {},
        "domain_actor_source": "greedy_fallback",
        "policy_architecture": "mlp",
        "message_iterations": None,
    }
