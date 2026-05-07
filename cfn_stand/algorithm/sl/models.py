from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn

from cfn_stand.algorithm.mate.lib.actor import Actor, DomainActor
from cfn_stand.config import Config


class HybridHGActor(nn.Module):
    """
    Adapts a flat SL state into per-node features for the graph actor used in
    the RL stack. The first global_feature_dim values are repeated for every
    graph node, matching the RL GNN state adapter.
    """

    def __init__(
        self,
        graph: Any,
        per_node_feature_dim: int,
        global_feature_dim: int,
        message_iterations: int,
        dropout_rate: float,
    ):
        super().__init__()
        self.global_feature_dim = int(global_feature_dim)
        self.per_node_feature_dim = int(per_node_feature_dim)
        self.n_nodes = len([node for node in graph.nodes if node != "graph_data"])
        self.flat_input_size = self.global_feature_dim + self.n_nodes * self.per_node_feature_dim
        self.actor_input_num_features = self.global_feature_dim + self.per_node_feature_dim
        self.actor = Actor(
            graph,
            num_actions=1,
            num_features=self.actor_input_num_features,
            message_iterations=message_iterations,
            dropout_rate=dropout_rate,
        )
        self.built = False

    def _adapt_state(self, state_input) -> torch.Tensor:
        device = self.actor.read_fc1.weight.device
        x = state_input if isinstance(state_input, torch.Tensor) else torch.as_tensor(
            state_input,
            dtype=torch.float32,
            device=device,
        )
        x = x.to(device=device, dtype=torch.float32)

        squeezed = False
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeezed = True

        if x.size(-1) != self.flat_input_size:
            raise ValueError(
                f"Unexpected flat state size {x.size(-1)} for hybrid_gnn; "
                f"expected {self.flat_input_size}"
            )

        global_state = x[:, :self.global_feature_dim]
        node_state = x[:, self.global_feature_dim:].view(
            x.size(0),
            self.n_nodes,
            self.per_node_feature_dim,
        )
        repeated_global = global_state.unsqueeze(1).expand(
            x.size(0),
            self.n_nodes,
            self.global_feature_dim,
        )
        actor_input = torch.cat([repeated_global, node_state], dim=-1).reshape(x.size(0), -1)
        return actor_input[0] if squeezed else actor_input

    def forward(self, state_input) -> torch.Tensor:
        return self.actor(self._adapt_state(state_input))

    def call(self, state_input):
        return self.forward(state_input)

    def build(self, input_shape: tuple | None = None):
        self.actor.build(input_shape=input_shape)
        self.built = True

    def _set_inputs(self, *args, **kwargs):
        return self.actor._set_inputs(*args, **kwargs)


class SupervisedPolicy(nn.Module):
    """
    Supervised policy for SL experiments.

    - `mlp`: HG and domain heads both use DomainActor.
    - `hybrid_gnn`: HG and domain heads both use the RL graph actor.
    """

    def __init__(self, env: Any):
        super().__init__()
        self.domain_sequence = [str(domain_id) for domain_id in env.domain_ids]
        cfg = Config.config()
        sl_cfg = getattr(cfg, "sl", None) if cfg is not None else None
        mate_cfg = getattr(cfg, "mate", None) if cfg is not None else None

        self.model_type = str(getattr(sl_cfg, "model_type", "mlp")).lower()
        dropout_rate = float(getattr(sl_cfg, "dropout_rate", 0.15))
        message_iterations = int(getattr(mate_cfg, "message_iterations", 0) or 0)

        if self.model_type == "mlp":
            self.hg_actor = DomainActor(
                env.get_hyper_graph(),
                num_features=env.hg_num_features,
                dropout_rate=dropout_rate,
            )
        elif self.model_type == "hybrid_gnn":
            self.hg_actor = HybridHGActor(
                env.get_hyper_graph(),
                per_node_feature_dim=env.hg_num_features,
                global_feature_dim=4,
                message_iterations=message_iterations,
                dropout_rate=dropout_rate,
            )
        else:
            raise ValueError(f"Unsupported SL model_type '{self.model_type}'")
        self.hg_actor.build()

        self.domain_actors = nn.ModuleDict()
        for domain_id in env.domain_ids:
            if self.model_type == "mlp":
                actor = DomainActor(
                    env.get_domain_graph(domain_id),
                    num_features=env.num_features,
                    dropout_rate=dropout_rate,
                )
            else:
                actor = HybridHGActor(
                    env.get_domain_graph(domain_id),
                    per_node_feature_dim=env.num_features,
                    global_feature_dim=4,
                    message_iterations=message_iterations,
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
                "model_type": self.model_type,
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
        payload_model_type = str(payload.get("model_type", self.model_type)).lower()
        if payload_model_type != self.model_type:
            raise ValueError(
                f"Checkpoint model_type '{payload_model_type}' does not match current policy "
                f"model_type '{self.model_type}'"
            )
        self.hg_actor.load_state_dict(payload["hg_actor"])
        for domain_id, actor_state in payload["domain_actors"].items():
            self.domain_actors[str(domain_id)].load_state_dict(actor_state)
        return model_path
