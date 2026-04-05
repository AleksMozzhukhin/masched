from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn

from cfn_stand.algorithm.mate.lib.actor import DomainActor
from cfn_stand.config import Config


class SupervisedPolicy(nn.Module):
    """
    Supervised policy with the same actor family as the current
    IndependentDomainEnvironment PPO pipeline: per-domain actors + one hg actor.
    """

    def __init__(self, env: Any):
        super().__init__()
        self.domain_sequence = [str(domain_id) for domain_id in env.domain_ids]
        cfg = Config.config()
        sl_cfg = getattr(cfg, "sl", None) if cfg is not None else None
        dropout_rate = float(getattr(sl_cfg, "dropout_rate", 0.15))

        self.hg_actor = DomainActor(
            env.get_hyper_graph(),
            num_features=env.hg_num_features,
            dropout_rate=dropout_rate,
        )
        self.hg_actor.build()

        self.domain_actors = nn.ModuleDict()
        for domain_id in env.domain_ids:
            actor = DomainActor(
                env.get_domain_graph(domain_id),
                num_features=env.num_features,
                dropout_rate=dropout_rate,
            )
            actor.build()
            self.domain_actors[str(domain_id)] = actor

    def domain_logits(self, domain_id: str, state):
        return self.domain_actors[str(domain_id)](state)

    def hg_logits(self, state):
        return self.hg_actor(state)

    def save(self, model_dir: str) -> str:
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, "policy.pt")
        torch.save(
            {
                "hg_actor": self.hg_actor.state_dict(),
                "domain_actors": {
                    domain_id: actor.state_dict()
                    for domain_id, actor in self.domain_actors.items()
                },
            },
            model_path,
        )
        return model_path

    def load(self, model_dir: str, map_location: str | torch.device = "cpu") -> str:
        model_path = os.path.join(model_dir, "policy.pt")
        payload = torch.load(model_path, map_location=map_location)
        self.hg_actor.load_state_dict(payload["hg_actor"])
        for domain_id, actor_state in payload["domain_actors"].items():
            self.domain_actors[str(domain_id)].load_state_dict(actor_state)
        return model_path
