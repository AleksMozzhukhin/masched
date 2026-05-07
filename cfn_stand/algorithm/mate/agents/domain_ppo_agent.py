from __future__ import annotations

import csv
import itertools
import json
import os
import random
import copy
import multiprocessing
from collections import defaultdict
from typing import Any, Optional, Union

import gin
import numpy as np
import torch
from torch.distributions import Categorical
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_

import time
from cfn_stand.config import Config
from cfn_stand.vector_env import CustomSubprocVecEnv
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.algorithm.mate.agents.checkpoint_utils import (
    build_independent_ppo_checkpoint_payload,
    load_independent_ppo_policy_payload,
)
from cfn_stand.algorithm.mate.environment.domain_environment import (
    BaseDomainEnvironment, GNNDomainEnvironment, IndependentDomainEnvironment
)
from cfn_stand.algorithm.mate.lib.actor import Actor, DomainActor
from cfn_stand.algorithm.mate.lib.critic import Critic, DomainCritic
from cfn_stand.import_utils import dynamic_import
from cfn_stand.penalty_consistency import replay_schedule_penalty
from cfn_stand.utils import get_task_fraction
from cfn_stand.history import HistoryTracker

from logging import getLogger

LOG = getLogger(__name__)
if LOG.hasHandlers():
    LOG.handlers.clear()
# TODO calculate it based on topology
decision_time = 0


class _FlatStateGraphModel(torch.nn.Module):
    """
    Adapts the flat IndependentDomainEnvironment state into the graph actor/critic
    input format. The first 4 task-level features are repeated for every node so
    the GNN gets the same task context as the MLP policy.
    """

    def __init__(self, graph_model: torch.nn.Module, graph, per_node_feature_dim: int, global_feature_dim: int = 4):
        super().__init__()
        self.graph_model = graph_model
        self.global_feature_dim = int(global_feature_dim)
        self.per_node_feature_dim = int(per_node_feature_dim)
        self.n_nodes = len([node for node in graph.nodes if node != "graph_data"])
        self.input_size = self.global_feature_dim + self.n_nodes * self.per_node_feature_dim
        self.graph_num_features = self.global_feature_dim + self.per_node_feature_dim
        self.graph_input_size = self.n_nodes * self.graph_num_features
        self.num_features = self.graph_num_features
        self.built = False
        for attr in (
            "node_state_size",
            "message_iterations",
            "aggregation",
            "final_hidden_layer_size",
            "dropout_rate",
            "activation_fn",
            "final_activation_fn",
        ):
            if hasattr(graph_model, attr):
                setattr(self, attr, getattr(graph_model, attr))

    def _adapt_state(self, state_input) -> torch.Tensor:
        device = next(self.graph_model.parameters()).device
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

        if x.size(-1) == self.graph_input_size:
            return x[0] if squeezed else x
        if x.size(-1) != self.input_size:
            raise ValueError(
                f"Unexpected graph policy state size {x.size(-1)}; "
                f"expected flat {self.input_size} or graph {self.graph_input_size}"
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
        graph_input = torch.cat([repeated_global, node_state], dim=-1).reshape(x.size(0), -1)
        return graph_input[0] if squeezed else graph_input

    def forward(self, state_input) -> torch.Tensor:
        return self.graph_model(self._adapt_state(state_input))

    def call(self, state_input):
        return self.forward(state_input)

    def build(self, input_shape: Optional[tuple] = None):
        self.graph_model.build(input_shape=input_shape)
        self.built = True

    def _set_inputs(self, *args, **kwargs):
        return self.graph_model._set_inputs(*args, **kwargs)


@gin.configurable
class BaseDomainPPOAgent(object):
    """An implementation of a GNN-based PPO Agent"""

    def __init__(self,
                 env: BaseDomainEnvironment,
                 message_iterations,
                 plot_period=1000,
                 critic_loss_factor=0.5,
                 entropy_loss_factor=0.0005,
                 normalize_advantages=True,
                 max_grad_norm=1.0,
                 gamma=0.99,
                 gae_lambda=0.95,
                 epochs=3,
                 eval_period=150,
                 optimizer=None,
                 base_dir='logs',
                 checkpoint_dir='checkpoints',
                 save_checkpoints=True,
                 greedy_eplison=1,
                 # THE REST ARE EXPERIMENTAL
                 clip_param=0.12,
                 epsilon_decrease_period=5,
                 epsilon_decrease_value=0,
                 epsilon_min=0.05,
                 normalize_rewards=False,
                 hg_use_greedy=False,
                 batch_size=256,  # was 25
                 partial_history_size=2048,  # was 0
                 device_preference='cpu',
                 num_envs=None,
                 # adaptive slowdown near greedy/best phi
                 conservative_warmup_episodes=5,
                 conservative_phi_tolerance=0.05,
                 aggressive_lr_multiplier=1.2,
                 conservative_lr_multiplier=0.35,
                 conservative_clip_multiplier=0.5,
                 conservative_entropy_multiplier=0.7,
                 conservatism_smoothing=0.2,
                 min_lr_multiplier=0.05,
                 freeze_conservatism_level=0.6,
                 min_eps=0.02,
                 epoch_shrink_strength=0.6,
                 greedy_phi_reference=None,
                 ):
        self.env = env
        self.num_envs = num_envs if num_envs is not None else max(2, multiprocessing.cpu_count())

        if self.num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {self.num_envs}")
        print(num_envs)
        # If num_envs=1, we could skip SubprocVecEnv, but keep it for code uniformity.
        # Single-process overhead is small compared to env computation.

        def make_silent_env(env_orig):
            new_env = copy.deepcopy(env_orig)
            if hasattr(new_env, 'disable_logging'):
                new_env.disable_logging()
            else:
                new_env.logging_enabled = False
            return new_env

        vec_init_start = time.perf_counter()
        self.vec_env = CustomSubprocVecEnv([lambda: make_silent_env(env) for _ in range(self.num_envs)])
        self.vec_env_init_seconds = time.perf_counter() - vec_init_start
        LOG.info("VEC_ENV_INIT_SEC=%.6f", float(self.vec_env_init_seconds))
        self.number_of_domains = self.env.number_of_domains()
        self.message_iterations = message_iterations
        self._get_actor_critic_functions()

        # 1. Choose the best training device (GPU/MPS/CPU) once
        self.train_device = self._select_device(device_preference)
        LOG.info("Training device selected: %s", self.train_device)

        # 2. Rollout always runs on CPU models; training may use a separate accelerator copy.
        self.rollout_device = torch.device("cpu")
        self.device = self.rollout_device
        self._separate_train_models = self.train_device.type != "cpu"

        if self._separate_train_models:
            # Create a separate training copy of the models on the accelerator.
            self.train_hg_actor = copy.deepcopy(self.hg_actor)
            self.train_hg_critic = copy.deepcopy(self.hg_critic)
            self.train_domain_actors = {k: copy.deepcopy(v) for k, v in self.domain_actors.items()}
            self.train_domain_critics = {k: copy.deepcopy(v) for k, v in self.domain_critics.items()}
            self._move_model_set_to(
                self.train_device,
                self.train_hg_actor,
                self.train_hg_critic,
                self.train_domain_actors,
                self.train_domain_critics,
                optimizer=None,
            )
        else:
            # Shared models (CPU-only training)
            self.train_hg_actor = self.hg_actor
            self.train_hg_critic = self.hg_critic
            self.train_domain_actors = self.domain_actors
            self.train_domain_critics = self.domain_critics

        # TensorFlow used tf.keras.optimizers.Adam here.
        # PyTorch uses torch.optim.Adam.
        # All actors/critics (hypergraph + per-domain) are optimized with one optimizer,
        # as before: one optimizer for all trainable_variables.
        if optimizer is None:
            params = []
            params += list(self.train_hg_actor.parameters())
            params += list(self.train_hg_critic.parameters())
            for _domain_id, domain_actor in self.train_domain_actors.items():
                params += list(domain_actor.parameters())
            for _domain_id, domain_critic in self.train_domain_critics.items():
                params += list(domain_critic.parameters())

            self.optimizer = optim.Adam(
                params,
                lr=0.0001,
                betas=(0.9, 0.999),
                eps=1e-5,
            )
        else:
            self.optimizer = optimizer

        self.critic_loss_factor = critic_loss_factor
        self.entropy_loss_factor = entropy_loss_factor
        self.normalize_advantages = normalize_advantages
        self.max_grad_norm = max_grad_norm

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.epochs = epochs
        self.eval_period = eval_period
        self.base_dir = base_dir
        self.checkpoint_dir = checkpoint_dir
        self.save_checkpoints = save_checkpoints
        self.reload_model = False
        self.eps = max(greedy_eplison, epsilon_min)
        self.plot_period = plot_period
        self.tracker = HistoryTracker()

        # EXPERIMENTAL
        # how often to decrease epsilon (number of episodes)
        self.epsilon_decrease_period = epsilon_decrease_period
        # by how much to decrease epsilon in each period
        # epsilon varies from starting value in config (mate.greedy_epsilon) to 0, so set these two values accordingly
        self.epsilon_decrease_value = epsilon_decrease_value
        self.epsilon_min = epsilon_min

        # if true, node candidates will be chosen by greedy algorithm
        # heuristic is controlled by environment's 'hg_greedy_heuristic' parameter
        self.hg_use_greedy = hg_use_greedy

        # PPO learns by taking a random sample (batch) of actions-rewards from the whole episode
        #   and feeding them to gradient calculation algorithm
        # this parameter controls the size of this batch
        self.batch_size = batch_size
        # if set to positive value, general advantage estimation and PPO learning
        #   happen on action-reward history of the given size
        # this is different from batch size in a sense that batches are taken from the history,
        #   and this parameter controls the size of the history
        # for example (very simplified):
        #   batch_size = 25, partial_history_size = 100, number of tasks = 1000:
        #       PPO will learn 10 times, each time it will be on the history of 100 actions,
        #           during learning it will take random batches of 25 from these 100 actions
        #   batch_size = 50, partial_history_size = 0, number of tasks = 500:
        #       PPO will learn 1 time on the whole history of 500 actions
        #           during learning it will take random batches of 50 from these 500 actions
        # this was introduced because on very long lists of tasks it is unknown if small batch size is adequate
        self.partial_history_size = partial_history_size
        # PPO limits how large changes to model can be
        #   this is kinda like percentage of how different new NN weights can be from old ones
        self.clip_param = clip_param
        # reward normalization can make reward scale jump between episodes
        self.normalize_rewards = normalize_rewards

        # adaptive conservatism settings
        self._base_lr = self.optimizer.param_groups[0]['lr']
        self._base_clip_param = clip_param
        self._base_entropy_loss_factor = entropy_loss_factor
        self.aggressive_lr_multiplier = aggressive_lr_multiplier
        self.conservative_lr_multiplier = conservative_lr_multiplier
        self.conservative_clip_multiplier = conservative_clip_multiplier
        self.conservative_entropy_multiplier = conservative_entropy_multiplier
        self.conservative_phi_tolerance = conservative_phi_tolerance
        self.conservatism_smoothing = conservatism_smoothing
        self.conservative_warmup_episodes = conservative_warmup_episodes
        self.greedy_phi_reference = greedy_phi_reference
        self.min_lr_multiplier = min_lr_multiplier
        self.freeze_conservatism_level = freeze_conservatism_level
        self.min_eps = min_eps
        self.epoch_shrink_strength = epoch_shrink_strength
        self.best_phi = None
        self._best_ckpt_phi: Optional[float] = None
        self._conservatism_level = 0.0
        self._adaptive_epochs = self.epochs
        self._base_eps = self.eps
        # Load strict test period from config
        _cfg = Config.config()
        cfg_mate = getattr(_cfg, "mate", None) if _cfg else None
        self.detailed_mode = bool(getattr(cfg_mate, "detailed_mode", False)) if cfg_mate else False
        self.strict_test_period = int(getattr(cfg_mate, "strict_test_period", 0) or 0) if cfg_mate else 0
        if self.detailed_mode:
            # Detailed mode forces strict evaluation each episode (ignore flag)
            self.strict_test_period = 1

        # Keep plot_period from config; batching handled by HistoryTracker.
        self.tracker.set_plot_period(self.plot_period)

        cfg = Config.config()
        self.telemetry_enabled = bool(getattr(getattr(cfg, "mate", None), "telemetry_enabled", False)) if cfg else False
        self.train_task_sampling_strategy = (
            getattr(getattr(cfg, "mate", None), "train_task_sampling_strategy", "single") if cfg else "single"
        )
        self.train_task_weights = list(getattr(getattr(cfg, "mate", None), "train_task_weights", []) or []) if cfg else []
        self.save_intermediate_checkpoints = bool(
            getattr(getattr(cfg, "mate", None), "save_intermediate_checkpoints", False)
        ) if cfg else False
        self.checkpoint_every_n_episodes = int(
            getattr(getattr(cfg, "mate", None), "checkpoint_every_n_episodes", 0) or 0
        ) if cfg else 0
        self.training_task_suites: list[dict[str, Any]] = []
        self.validation_task_suites: list[dict[str, Any]] = []
        self.current_train_suite: Optional[dict[str, Any]] = None

        self.set_experiment_identifier(False)

    def _mps_is_available(self):
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    def _move_model_set_to(self, target_device_input, hg_actor, hg_critic, domain_actors, domain_critics, optimizer=None):
        """
        Move a specific model set to the target device.
        """
        target_device = torch.device(target_device_input)

        if hg_actor is not None:
            hg_actor.to(target_device)
        if hg_critic is not None:
            hg_critic.to(target_device)
        if domain_actors:
            for actor in domain_actors.values():
                actor.to(target_device)
        if domain_critics:
            for critic in domain_critics.values():
                critic.to(target_device)

        # Move optimizer state if provided
        if optimizer is not None:
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(target_device)

    def _move_models_to(self, target_device_input):
        """
        Moves rollout models to the specified device (legacy helper).
        """
        target_device = torch.device(target_device_input)
        self.device = target_device
        opt = self.optimizer if not getattr(self, "_separate_train_models", False) else None
        self._move_model_set_to(
            target_device,
            self.hg_actor,
            self.hg_critic,
            self.domain_actors,
            self.domain_critics,
            optimizer=opt,
        )

    def _select_device(self, preference):
        """Selects and returns a torch.device for training."""
        pref = (preference or 'auto').lower()

        # 1. Explicit request
        if pref == 'cuda':
            if torch.cuda.is_available():
                return torch.device("cuda")
            LOG.warning("CUDA requested but not available. Falling back to auto.")
        elif pref == 'mps':
            if self._mps_is_available():
                return torch.device("mps")
            LOG.warning("MPS requested but not available. Falling back to auto.")
        elif pref == 'cpu':
            return torch.device("cpu")

        # 2. Automatic selection
        if torch.cuda.is_available():
            return torch.device("cuda")
        if self._mps_is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @staticmethod
    def _state_dict_to_cpu(src_model):
        return {k: v.detach().cpu() for k, v in src_model.state_dict().items()}

    def _telemetry_time_path(self) -> str:
        folder = getattr(HistoryTracker, "_result_folder", ".")
        return os.path.join(folder, "episode_time_sec.jsonl")

    def _append_episode_time(self, episode: int, elapsed_sec: float, duration_sec: float) -> None:
        path = self._telemetry_time_path()
        payload = {
            "episode": int(episode),
            "elapsed_sec": float(elapsed_sec),
            "duration_sec": float(duration_sec),
            "wall_time": float(time.time()),
        }
        try:
            base_dir = os.path.dirname(path)
            if base_dir:
                os.makedirs(base_dir, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError:
            LOG.warning("Failed to write telemetry time to %s", path, exc_info=True)

    def _sync_train_to_rollout(self):
        if not getattr(self, "_separate_train_models", False):
            return
        self.hg_actor.load_state_dict(self._state_dict_to_cpu(self.train_hg_actor))
        self.hg_critic.load_state_dict(self._state_dict_to_cpu(self.train_hg_critic))
        for k, actor in self.domain_actors.items():
            actor.load_state_dict(self._state_dict_to_cpu(self.train_domain_actors[k]))
        for k, critic in self.domain_critics.items():
            critic.load_state_dict(self._state_dict_to_cpu(self.train_domain_critics[k]))

    def set_checkpoint_dir(self, checkpoint_dir):
        self.checkpoint_dir = checkpoint_dir
        self._write_task_suite_manifest()

    @staticmethod
    def _json_default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        if isinstance(obj, set):
            return list(obj)
        return str(obj)

    def _append_jsonl(self, file_name: str, payload: dict[str, Any]) -> None:
        if not self.save_checkpoints:
            return
        try:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            path = os.path.join(self.checkpoint_dir, file_name)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False, default=self._json_default) + "\n")
        except OSError:
            LOG.warning("Failed to write %s", file_name, exc_info=True)

    @staticmethod
    def _suite_manifest_entry(suite: dict[str, Any]) -> dict[str, Any]:
        tasks = list(suite.get("tasks", []) or [])
        start_times = [int(getattr(task, "start_time", 0)) for task in tasks]
        return {
            "name": str(suite.get("name", "")),
            "path": str(suite.get("path", "")),
            "tasks": int(len(tasks)),
            "first_start_time": min(start_times) if start_times else None,
            "last_start_time": max(start_times) if start_times else None,
        }

    def _write_task_suite_manifest(self) -> None:
        if not self.save_checkpoints:
            return
        if not self.training_task_suites and not self.validation_task_suites:
            return
        payload = {
            "train_task_sampling_strategy": self.train_task_sampling_strategy,
            "train_task_weights": self.train_task_weights,
            "training_task_suites": [self._suite_manifest_entry(s) for s in self.training_task_suites],
            "validation_task_suites": [self._suite_manifest_entry(s) for s in self.validation_task_suites],
        }
        try:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            with open(os.path.join(self.checkpoint_dir, "task_suites_manifest.json"), "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2, default=self._json_default)
        except OSError:
            LOG.warning("Failed to write task_suites_manifest.json", exc_info=True)

    def set_training_task_suites(self, suites: list[dict[str, Any]]) -> None:
        self.training_task_suites = list(suites or [])
        self._write_task_suite_manifest()

    def set_validation_task_suites(self, suites: list[dict[str, Any]]) -> None:
        self.validation_task_suites = list(suites or [])
        self._write_task_suite_manifest()

    def _select_training_suite(self, episode_idx: int) -> Optional[dict[str, Any]]:
        if not self.training_task_suites:
            return None

        strategy = str(self.train_task_sampling_strategy or "round_robin").lower()
        if strategy in ("single", "first"):
            return self.training_task_suites[0]
        if strategy == "uniform":
            return random.choice(self.training_task_suites)
        if strategy == "weighted":
            weights = self.train_task_weights
            if len(weights) != len(self.training_task_suites):
                LOG.warning(
                    "train_task_weights length does not match train_task_files; falling back to round_robin."
                )
            else:
                return random.choices(self.training_task_suites, weights=weights, k=1)[0]

        return self.training_task_suites[episode_idx % len(self.training_task_suites)]

    def _activate_training_suite(self, episode_idx: int) -> Optional[dict[str, Any]]:
        suite = self._select_training_suite(episode_idx)
        if suite is None:
            self.current_train_suite = None
            return None
        self.current_train_suite = suite
        self.env.set_current_tasks(copy.deepcopy(list(suite.get("tasks", []) or [])))
        payload = {
            "episode": int(episode_idx),
            "suite": str(suite.get("name", "")),
            "path": str(suite.get("path", "")),
            "tasks": int(len(suite.get("tasks", []) or [])),
            "strategy": str(self.train_task_sampling_strategy),
        }
        self._append_jsonl("train_suite_trace.jsonl", payload)
        LOG.info(
            "TRAIN_SUITE episode=%d name=%s tasks=%d strategy=%s",
            episode_idx,
            payload["suite"],
            payload["tasks"],
            payload["strategy"],
        )
        return suite

    def _summarize_metrics(self, metrics: dict[str, Any]) -> dict[str, Any]:
        return {
            "phi": float(metrics.get("phi", 0.0)),
            "tasks_placed": int(metrics.get("tasks_placed", 0)),
            "failures_deadline_mem_transfer": metrics.get("failures_deadline_mem_transfer", [0, 0, 0]),
            "phi_history": metrics.get("phi_history", []),
            "phi_load_cpu": metrics.get("phi_load_cpu", []),
            "phi_load_memory": metrics.get("phi_load_memory", []),
            "phi_deviation_cpu": metrics.get("phi_deviation_cpu", []),
            "phi_deviation_memory": metrics.get("phi_deviation_memory", []),
            "rewards": metrics.get("rewards", []),
            "chosen_nodes": metrics.get("chosen_nodes", []),
            "constraints": metrics.get("constraints", []),
            "penalties_unscaled": metrics.get("penalties_unscaled", []),
            "penalties": metrics.get("penalties", []),
        }

    def _run_strict_validation(self, episode_idx: int) -> dict[str, Any]:
        suites = self.validation_task_suites or []
        previous_tasks = copy.deepcopy(list(getattr(self.env, "current_tasks", []) or []))
        suite_records: list[dict[str, Any]] = []

        try:
            for suite in suites:
                self.env.set_current_tasks(copy.deepcopy(list(suite.get("tasks", []) or [])))
                metrics = self.evaluate_on_env(
                    self.env,
                    eps=0.0,
                    device=str(self.rollout_device),
                    model_set="rollout",
                )
                summary = self._summarize_metrics(metrics)
                record = {
                    "episode": int(episode_idx),
                    "suite": str(suite.get("name", "")),
                    "path": str(suite.get("path", "")),
                    **summary,
                }
                suite_records.append(record)
                self._append_jsonl("strict_validation_metrics.jsonl", record)
                LOG.info(
                    "STRICT_VALIDATION episode=%d suite=%s phi=%.6f tasks_placed=%d failures=%s",
                    episode_idx,
                    record["suite"],
                    float(record["phi"]),
                    int(record["tasks_placed"]),
                    record["failures_deadline_mem_transfer"],
                )
        finally:
            self.env.set_current_tasks(previous_tasks)

        if not suite_records:
            return {}

        phis = [float(record["phi"]) for record in suite_records]
        penalties = []
        for record in suite_records:
            pen_hist = record.get("penalties", [])
            if isinstance(pen_hist, list) and pen_hist:
                penalties.append(float(pen_hist[-1]))
        aggregate_penalty = float(np.mean(penalties)) if penalties else 0.0
        aggregate = {
            "episode": int(episode_idx),
            "phi": float(np.mean(phis)),
            "phi_history": [float(np.mean(phis))],
            "penalties": [aggregate_penalty],
            "tasks_placed": int(sum(int(record.get("tasks_placed", 0)) for record in suite_records)),
            "failures_deadline_mem_transfer": [
                int(sum((record.get("failures_deadline_mem_transfer", [0, 0, 0]) or [0, 0, 0])[i]
                        for record in suite_records))
                for i in range(3)
            ],
            "source": "strict_validation_mean",
            "suite_metrics": [
                {
                    "suite": record["suite"],
                    "phi": float(record["phi"]),
                    "tasks_placed": int(record["tasks_placed"]),
                    "failures_deadline_mem_transfer": record["failures_deadline_mem_transfer"],
                }
                for record in suite_records
            ],
        }
        self._append_jsonl("strict_validation_mean.jsonl", aggregate)
        LOG.info(
            "STRICT_VALIDATION_MEAN episode=%d phi=%.6f suites=%s",
            episode_idx,
            float(aggregate["phi"]),
            ",".join(str(record["suite"]) for record in suite_records),
        )
        return aggregate

    def _checkpoint_period(self) -> int:
        if self.checkpoint_every_n_episodes > 0:
            return self.checkpoint_every_n_episodes
        return int(self.plot_period or 0)

    def _get_actor_critic_functions(self):
        # Note: get_hyper_graph() and get_domain_graph() return MultiGraph, but Actor/Critic
        # accept any graph type that networkx supports. The type mismatch is intentional.
        self.hg_actor = Actor(self.env.get_hyper_graph(), num_actions=1, num_features=self.env.num_features,  # type: ignore[arg-type]
                              message_iterations=self.message_iterations)
        self.hg_actor.build()
        self.domain_actors: dict = {}
        for domain_id in self.env.domain_ids:
            # TODO different number of message iterations for each domain
            domain_actor = Actor(self.env.get_domain_graph(domain_id), num_actions=1,  # type: ignore[arg-type]
                                 num_features=self.env.num_features, message_iterations=self.message_iterations)
            domain_actor.build()
            self.domain_actors[domain_id] = domain_actor

        self.hg_critic = Critic(self.env.get_hyper_graph(), num_features=self.env.num_features,  # type: ignore[arg-type]
                                message_iterations=self.message_iterations)
        self.hg_critic.build()
        self.domain_critics: dict = {}
        for domain_id in self.env.domain_ids:
            # TODO different number of message iterations for each domain
            domain_critic = Critic(self.env.get_domain_graph(domain_id), num_features=self.env.num_features,  # type: ignore[arg-type]
                                   message_iterations=self.message_iterations)
            domain_critic.build()
            self.domain_critics[domain_id] = domain_critic

    def _calc_gae(self, rewards, values, last_value):
        last_gae_lambda = 0
        advantages = np.zeros_like(values, dtype=np.float32)
        n_horizons = len(rewards)
        for i in reversed(range(n_horizons)):
            if i == n_horizons - 1:
                next_value = last_value
            else:
                next_value = values[i + 1]
            delta = rewards[i] + self.gamma * next_value - values[i]
            advantages[i] = last_gae_lambda = delta + self.gamma * self.gae_lambda * last_gae_lambda
        returns = values + advantages
        if self.normalize_advantages:
            advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)
        return returns, advantages

    def gae_estimation_partial(self, rewards, values, last_value):
        # rewards = rewards / (np.std(rewards) + 1e-8)
        advantages = np.zeros_like(values, dtype=np.float32)
        returns = np.zeros_like(values, dtype=np.float32)
        for start in range(0, len(rewards), 100):
            end = min(start + 100, len(values))
            last_value = values[end] if end < len(values) else last_value
            batch_returns, batch_advantages = self._calc_gae(rewards[start:end], values[start:end], last_value)
            advantages[start:end] = batch_advantages
            returns[start:end] = batch_returns
        return returns, advantages

    def gae_estimation_full(self, rewards, values, last_value):
        # rewards = rewards / (np.std(rewards) + 1e-8)
        return self._calc_gae(rewards, values, last_value)

    def _normalize_rewards_inplace(self, rewards: np.ndarray, used_mask: Optional[np.ndarray] = None):
        """
        Нормализация наград внутри эпизода (mean/std) для стабильности обучения.
        Если передан used_mask, нормализуем только отмеченные элементы.
        """
        if not self.normalize_rewards:
            return rewards
        if used_mask is not None:
            sub = rewards[used_mask]
            if sub.size == 0:
                return rewards
            mean = sub.mean()
            std = sub.std()
            sub_norm = (sub - mean) / (std + 1e-8)
            rewards[used_mask] = sub_norm
        else:
            mean = rewards.mean()
            std = rewards.std()
            rewards -= mean
            rewards /= (std + 1e-8)
        return rewards

    def gae_estimation_masked(self, rewards, values, last_value, used_mask):
        """
        GAE только по тем шагам, где used_mask=True.
        Для остальных индексов возвращает нули, чтобы последующая маска просто выбрала нужные позиции.
        """
        values_with_bootstrap = np.concatenate([values, np.asarray([last_value], dtype=np.float32)])
        advantages = np.zeros_like(values, dtype=np.float32)
        returns = np.zeros_like(values, dtype=np.float32)
        last_gae_lambda = 0.0

        for i in reversed(range(len(rewards))):
            if not used_mask[i]:
                # разрыв траектории для домена: обнуляем накопленный GAE
                last_gae_lambda = 0.0
                continue
            next_value = values_with_bootstrap[i + 1]
            delta = rewards[i] + self.gamma * next_value - values[i]
            last_gae_lambda = delta + self.gamma * self.gae_lambda * last_gae_lambda
            advantages[i] = last_gae_lambda
            returns[i] = values[i] + last_gae_lambda

        if self.normalize_advantages and used_mask.any():
            mask_values = advantages[used_mask]
            advantages[used_mask] = (mask_values - np.mean(mask_values)) / (np.std(mask_values) + 1e-8)
        return returns, advantages

    def prepare_domain_history(self, n_tasks, domain_id):  # type: ignore[override]
        states = np.zeros((n_tasks, self.env.get_number_of_nodes(domain_id) *
                           self.domain_actors[domain_id].num_features), dtype=np.float32)
        actions = np.zeros(n_tasks, dtype=np.float32)
        rewards = np.zeros(n_tasks, dtype=np.float32)
        log_probs = np.zeros(n_tasks, dtype=np.float32)
        values = np.zeros(n_tasks + 1, dtype=np.float32)
        probabilities: list = []

        used_flags = np.zeros(n_tasks, dtype=bool)
        action_masks: list[Optional[np.ndarray]] = [None] * n_tasks

        return states, actions, rewards, log_probs, values, probabilities, used_flags, action_masks

    def run_episode(self) -> Any:
        # to be declared by subclasses
        return {}

    def run_update(self, actor, critic, states, actions, returns, advantages, log_probs, action_masks=None):
        actor_losses, critic_losses, losses = [], [], []
        n_horizons = len(states)
        inds = np.arange(n_horizons)
        for _ in range(self._adaptive_epochs):
            np.random.shuffle(inds)
            for start in range(0, n_horizons, self.batch_size):
                end = start + self.batch_size
                minibatch_ind = inds[start:end]

                # Move the minibatch to GPU once
                states_batch = self._batch_to_device(states[minibatch_ind], torch.float32)
                actions_batch = self._batch_to_device(actions[minibatch_ind], torch.int64)
                returns_batch = self._batch_to_device(returns[minibatch_ind], torch.float32)
                advantages_batch = self._batch_to_device(advantages[minibatch_ind], torch.float32)
                old_logp_batch = self._batch_to_device(log_probs[minibatch_ind], torch.float32)
                masks_batch = None
                if action_masks is not None:
                    masks_batch = np.asarray(action_masks, dtype=object)[minibatch_ind]

                actor_loss, critic_loss, loss, grads = self.compute_losses_and_grads(
                    actor, critic, states_batch, actions_batch, returns_batch, advantages_batch, old_logp_batch,
                    action_masks=masks_batch
                )

                self.apply_grads(actor, critic, grads)

                actor_losses.append(actor_loss.detach().cpu().numpy())
                critic_losses.append(critic_loss.detach().cpu().numpy())
                losses.append(loss.detach().cpu().numpy())
        return actor_losses, critic_losses, losses

    def run_update_partial(self, rewards, values, last_value, states, actions, log_probs, domain_history, hg_action_masks):
        # нормализация наград для гиперграфа
        rewards = self._normalize_rewards_inplace(rewards)
        returns, advantages = self.gae_estimation_partial(rewards, values, last_value)
        for start in range(0, len(states), self.partial_history_size):
            end = min(start + self.partial_history_size, len(states))
            self.run_update(self.train_hg_actor, self.train_hg_critic,
                            states[start:end], actions[start:end], returns[start:end],
                            advantages[start:end], log_probs[start:end],
                            action_masks=hg_action_masks[start:end] if hg_action_masks is not None else None)

        for domain_id, history in domain_history.items():
            d_states, d_actions, d_rewards, d_log_probs, d_values, _, d_used, d_masks = history
            used_mask = np.asarray(d_used, dtype=bool)
            # нормализация наград только по используемым шагам домена
            d_rewards = self._normalize_rewards_inplace(d_rewards, used_mask)
            d_values_arr, d_last_value = d_values[:-1], d_values[-1]
            d_returns_full, d_advantages_full = self.gae_estimation_masked(
                d_rewards, d_values_arr, d_last_value, used_mask
            )

            for start in range(0, len(d_states), self.partial_history_size):
                end = min(start + self.partial_history_size, len(d_states))
                local_mask = np.asarray(d_used[start:end], dtype=bool)
                if not local_mask.any():
                    continue
                masks_slice = None
                if d_masks is not None:
                    masks_slice = np.asarray(d_masks[start:end])[local_mask]
                self.run_update(
                    self.train_domain_actors[domain_id], self.train_domain_critics[domain_id],
                    d_states[start:end][local_mask], d_actions[start:end][local_mask],
                    d_returns_full[start:end][local_mask], d_advantages_full[start:end][local_mask],
                    d_log_probs[start:end][local_mask],
                    action_masks=masks_slice)

    def run_update_full(self, rewards, values, last_value, states, actions, log_probs, domain_history, hg_action_masks):
        # нормализация наград для гиперграфа
        rewards = self._normalize_rewards_inplace(rewards)
        returns, advantages = self.gae_estimation_full(rewards, values, last_value)
        self.run_update(self.train_hg_actor, self.train_hg_critic, states, actions, returns, advantages, log_probs,
                        action_masks=hg_action_masks)
        for domain_id, history in domain_history.items():
            d_states, d_actions, d_rewards, d_log_probs, d_values, _, d_used, d_masks = history
            used_mask = np.asarray(d_used, dtype=bool)
            d_values_arr, d_last_value = d_values[:-1], d_values[-1]
            # нормализация наград только по используемым шагам домена
            d_rewards = self._normalize_rewards_inplace(d_rewards, used_mask)
            d_returns_full, d_advantages_full = self.gae_estimation_masked(
                d_rewards, d_values_arr, d_last_value, used_mask
            )
            if not used_mask.any():
                continue
            masks_used = None
            if d_masks is not None:
                masks_used = np.asarray(d_masks)[used_mask]
            self.run_update(
                self.train_domain_actors[domain_id], self.train_domain_critics[domain_id],
                d_states[used_mask], d_actions[used_mask],
                d_returns_full[used_mask], d_advantages_full[used_mask], d_log_probs[used_mask],
                action_masks=masks_used
            )

    def evaluate_on_env(self, env, *, eps: float = 0.0, device: str | None = None, model_set: str = "rollout"):
        """
        Strict evaluation on a single environment.
        - eps=0.0 => deterministic (no epsilon-greedy)
        - device defaults to rollout/train device based on model_set.
        Returns dict from env.get_episode_metrics() (phi computed as in plotter.py).
        """
        prev_eps = self.eps
        prev_device = getattr(self, "device", "cpu")
        prev_logging = getattr(env, "logging_enabled", None)
        prev_env_tracker_enabled = None
        prev_fail_tracker_enabled = None

        if model_set == "train":
            hg_actor = self.train_hg_actor
            hg_critic = self.train_hg_critic
            domain_actors = self.train_domain_actors
            domain_critics = self.train_domain_critics
            default_device = str(self.train_device)
        else:
            hg_actor = self.hg_actor
            hg_critic = self.hg_critic
            domain_actors = self.domain_actors
            domain_critics = self.domain_critics
            default_device = str(self.rollout_device)

        if device is None:
            device = default_device

        # Switch to strict mode
        self.eps = float(eps)

        # Disable env logging (JSON is written manually from strict metrics)
        if prev_logging is not None:
            env.logging_enabled = False
        if hasattr(env, "tracker") and hasattr(env.tracker, "_enabled"):
            prev_env_tracker_enabled = env.tracker._enabled
            env.tracker._enabled = False
        if hasattr(env, "_resource_manager") and hasattr(env._resource_manager, "fail_tracker"):
            ft = env._resource_manager.fail_tracker
            if hasattr(ft, "_enabled"):
                prev_fail_tracker_enabled = ft._enabled
                ft._enabled = False

        # Use selected device for tensor placement (models are already on it)
        self.device = torch.device(device)

        try:
            env.reset()
            task = env.get_next_task()

            while task:
                chosen_nodes = {}
                max_fractions = {}
                available_bw = {}

                for domain_id in env.domain_ids:
                    d_state = env.get_domain_state(task, domain_id)
                    _, _, _, d_logits = self.act(domain_actors[domain_id], d_state)

                    logits_np = d_logits.detach().cpu().numpy()
                    chosen_node, _, max_frac, avail_b = env.select_valid_node(
                        task, logits_np, domain_id, self.eps  # self.eps is already = eps
                    )

                    chosen_nodes[domain_id] = chosen_node
                    max_fractions[domain_id] = float(max_frac) if max_frac is not None else 0.0
                    available_bw[domain_id] = float(avail_b) if avail_b is not None else 0.0

                hg_state = env.get_hg_state(task, chosen_nodes, max_fractions)
                hg_action, _, _, hg_logits = self.act(hg_actor, hg_state)

                if not task.splittable:
                    action_idx, _ = env.select_valid_domain(
                        task,
                        hg_logits.detach().cpu().numpy(),
                        chosen_nodes,
                        self.eps,
                    )
                    _, next_task = env.step(action_idx, chosen_nodes, task, last=False)
                else:
                    action_idx = int(hg_action.item())
                    raw_p = np.array([float(x.detach().cpu().numpy()) for x in hg_logits], dtype=np.float64)
                    exps = np.exp(raw_p - np.max(raw_p))
                    probs = exps / np.sum(exps)

                    fracs = env.weights_to_fractions(probs, max_fractions)
                    actions_to_split = list(range(len(env.domain_ids)))

                    _, next_task = env.step_split(
                        actions_to_split, chosen_nodes, task, fracs,
                        available_bandwidths=available_bw, last=False
                    )

                task = next_task

            metrics = env.get_episode_metrics()
            return metrics

        finally:
            # Always clear this env history
            env.end_episode()

            # Restore agent parameters
            self.eps = prev_eps
            self.device = prev_device
            if prev_logging is not None:
                env.logging_enabled = prev_logging
            if prev_env_tracker_enabled is not None and hasattr(env, "tracker"):
                env.tracker._enabled = prev_env_tracker_enabled
            if prev_fail_tracker_enabled is not None and hasattr(env, "_resource_manager"):
                ft = env._resource_manager.fail_tracker
                ft._enabled = prev_fail_tracker_enabled

    def _run_penalty_consistency_check(self, stage: str) -> bool:
        label = str(stage).upper()
        try:
            tasks = list(getattr(self.env, "current_tasks", []) or [])
            if not tasks:
                LOG.warning("!!! PENALTY CONSISTENCY CHECK [%s] FAILED: no tasks available !!!", label)
                return False

            metrics = self.evaluate_on_env(
                self.env,
                eps=0.0,
                device=str(self.rollout_device),
                model_set="rollout",
            )
            penalties_unscaled = metrics.get("penalties_unscaled", [])
            if not penalties_unscaled:
                LOG.warning("!!! PENALTY CONSISTENCY CHECK [%s] FAILED: penalties_unscaled missing !!!", label)
                return False

            chosen_nodes = metrics.get("chosen_nodes", [])
            if not chosen_nodes:
                LOG.warning("!!! PENALTY CONSISTENCY CHECK [%s] FAILED: chosen_nodes missing !!!", label)
                return False

            cfg = Config.config()
            if cfg is None:
                LOG.warning("!!! PENALTY CONSISTENCY CHECK [%s] FAILED: config not loaded !!!", label)
                return False

            try:
                path_calculator = dynamic_import(cfg.path_calculator)
            except Exception:
                path_calculator = getattr(getattr(self.env, "_resource_manager", None), "_path_calculator", None)
                if path_calculator is None:
                    raise

            topology = self.env._resource_manager.get_global_graph()
            penalty_rl = float(penalties_unscaled[-1])
            penalty_replay = replay_schedule_penalty(tasks, chosen_nodes, topology, path_calculator, cfg)

            diff = penalty_rl - penalty_replay
            tol = 1e-6
            if abs(diff) > tol:
                LOG.warning(
                    "!!! PENALTY CONSISTENCY CHECK [%s] FAILED: rl=%.6f replay=%.6f diff=%.6f !!!",
                    label, penalty_rl, penalty_replay, diff
                )
                return False

            LOG.info("Penalty consistency check [%s] OK: penalty=%.6f", label, penalty_rl)
            return True
        except Exception:
            LOG.warning("!!! PENALTY CONSISTENCY CHECK [%s] FAILED WITH EXCEPTION !!!", label, exc_info=True)
            return False

    def train_and_evaluate(self):
        if self.plot_period and self.plot_period > 0:
            PhiCalculator.set_plot_period(self.plot_period)

        supports_strict = isinstance(self.env, IndependentDomainEnvironment)
        pre_ok = self._run_penalty_consistency_check("pre") if supports_strict else True

        tele = bool(getattr(self, "telemetry_enabled", False))
        if tele:
            self._telemetry_start_time = time.perf_counter()

        for training_episode in range(self.eval_period):
            LOG.info("Episode %d...", training_episode)
            train_suite = self._activate_training_suite(training_episode)
            train_suite_name = (
                str(train_suite.get("name", "")) if isinstance(train_suite, dict) else "tasks.json"
            )
            ep_start = time.perf_counter()
            rollout_sec = 0.0
            update_sec = 0.0
            metrics_sec = 0.0
            strict_sec = 0.0
            plot_sec = 0.0
            t0 = time.perf_counter()

            # Rollout on CPU models
            self.device = self.rollout_device
            t0 = time.perf_counter()
            result = self.run_episode()
            rollout_sec = time.perf_counter() - t0

            if isinstance(result, list):
                # Vectorized rollout path
                env_buffers = [b for b in result if b is not None]
                if not env_buffers:
                    continue

                t0 = time.perf_counter()

                # Aggregate HG buffers
                all_hg = defaultdict(list)
                domain_collections = {d_id: defaultdict(list) for d_id in self.env.domain_ids}
                for buf in env_buffers:
                    ptr = int(buf["ptr"])
                    if ptr <= 0:
                        continue

                    hg = buf["hg"]
                    rewards = hg["rewards"][:ptr].copy()
                    rewards = self._normalize_rewards_inplace(rewards)
                    returns, advantages = self.gae_estimation_full(
                        rewards, hg["values"][:ptr], hg["values"][ptr]
                    )
                    all_hg["states"].append(hg["states"][:ptr])
                    all_hg["actions"].append(hg["actions"][:ptr])
                    all_hg["log_probs"].append(hg["log_probs"][:ptr])
                    all_hg["returns"].append(returns)
                    all_hg["advantages"].append(advantages)
                    all_hg["action_masks"].extend(hg.get("action_masks", [None] * ptr)[:ptr])

                    for d_id in self.env.domain_ids:
                        db = buf["domains"][d_id]
                        d_rewards = db["rewards"][:ptr].copy()
                        d_rewards = self._normalize_rewards_inplace(d_rewards)
                        d_ret, d_adv = self.gae_estimation_full(
                            d_rewards, db["values"][:ptr], db["values"][ptr]
                        )
                        domain_collections[d_id]["states"].append(db["states"][:ptr])
                        domain_collections[d_id]["actions"].append(db["actions"][:ptr])
                        domain_collections[d_id]["log_probs"].append(db["log_probs"][:ptr])
                        domain_collections[d_id]["returns"].append(d_ret)
                        domain_collections[d_id]["advantages"].append(d_adv)
                        domain_collections[d_id]["action_masks"].extend(
                            db.get("action_masks", [None] * ptr)[:ptr]
                        )

                if not all_hg["states"]:
                    continue

                hg_states = np.concatenate(all_hg["states"], axis=0)
                hg_actions = np.concatenate(all_hg["actions"], axis=0).astype(np.int64, copy=False)
                hg_returns = np.concatenate(all_hg["returns"], axis=0)
                hg_adv = np.concatenate(all_hg["advantages"], axis=0)
                hg_log_probs = np.concatenate(all_hg["log_probs"], axis=0)
                hg_action_masks = all_hg.get("action_masks") or None

                self.device = self.train_device
                self.run_update(
                    self.train_hg_actor, self.train_hg_critic,
                    hg_states, hg_actions, hg_returns, hg_adv, hg_log_probs,
                    action_masks=hg_action_masks,
                )

                for d_id in self.env.domain_ids:
                    col = domain_collections[d_id]
                    if not col["states"]:
                        continue

                    d_states = np.concatenate(col["states"], axis=0)
                    d_actions = np.concatenate(col["actions"], axis=0).astype(np.int64, copy=False)
                    d_returns = np.concatenate(col["returns"], axis=0)
                    d_adv = np.concatenate(col["advantages"], axis=0)
                    d_log_probs = np.concatenate(col["log_probs"], axis=0)
                    d_action_masks = col.get("action_masks") or None

                    self.run_update(
                        self.train_domain_actors[d_id], self.train_domain_critics[d_id],
                        d_states, d_actions, d_returns, d_adv, d_log_probs,
                        action_masks=d_action_masks,
                    )

                self._sync_train_to_rollout()
                update_sec = time.perf_counter() - t0

                # ---------- training metrics from workers ----------
                metrics_list = []
                if hasattr(self, "vec_env") and self.vec_env is not None:
                    t0 = time.perf_counter()
                    metrics_list = self.vec_env.call_all("get_episode_metrics")
                    metrics_list = [m for m in metrics_list if isinstance(m, dict)]
                    self.vec_env.call_all("end_episode")
                    metrics_sec = time.perf_counter() - t0

                avg_phi = None
                avg_pen = 0.0
                if metrics_list:
                    avg_phi = float(np.mean([float(m.get("phi", 0.0)) for m in metrics_list]))
                    pen_terms = []
                    for m in metrics_list:
                        ph = m.get("penalties", [])
                        if isinstance(ph, list) and ph:
                            pen_terms.append(float(ph[-1]))
                    avg_pen = float(np.mean(pen_terms)) if pen_terms else 0.0
                    PhiCalculator.add_train_point(training_episode, avg_phi, avg_pen)
                    placed_terms = [int(m.get("tasks_placed", 0)) for m in metrics_list]
                    train_record = {
                        "episode": int(training_episode),
                        "suite": train_suite_name,
                        "avg_phi": avg_phi,
                        "avg_penalty": avg_pen,
                        "envs": int(len(metrics_list)),
                        "tasks_placed_mean": float(np.mean(placed_terms)) if placed_terms else 0.0,
                        "tasks_placed_min": int(min(placed_terms)) if placed_terms else 0,
                        "tasks_placed_max": int(max(placed_terms)) if placed_terms else 0,
                    }
                    self._append_jsonl("train_episode_metrics.jsonl", train_record)
                    self.tracker.add_value("train_suite", train_suite_name)

                # ---------- strict test ----------
                strict_metrics = None
                if supports_strict and self.strict_test_period > 0:
                    did_strict = (training_episode % self.strict_test_period == 0)
                    if did_strict:
                        t0 = time.perf_counter()
                        if self.validation_task_suites:
                            strict_metrics = self._run_strict_validation(training_episode)
                        else:
                            strict_metrics = self.evaluate_on_env(
                                self.env,
                                eps=0.0,
                                device=str(self.rollout_device),
                                model_set="rollout",
                            )
                            strict_record = {
                                "episode": int(training_episode),
                                "suite": train_suite_name,
                                **self._summarize_metrics(strict_metrics),
                            }
                            self._append_jsonl("strict_validation_metrics.jsonl", strict_record)
                        strict_sec = time.perf_counter() - t0

                logged_strict = False
                if isinstance(strict_metrics, dict) and ("phi" in strict_metrics):
                    strict_phi = float(strict_metrics["phi"])
                    strict_phi_hist = strict_metrics.get("phi_history", [])
                    if not strict_phi_hist:
                        strict_phi_hist = [strict_phi]
                    strict_pen_hist = strict_metrics.get("penalties", [])
                    strict_pen = float(strict_pen_hist[-1]) if isinstance(strict_pen_hist,
                                                                          list) and strict_pen_hist else 0.0

                    PhiCalculator.add_external_episode_data(strict_phi, strict_phi_hist, strict_pen, strict_pen_hist)
                    PhiCalculator.add_validation_point(training_episode, strict_phi, strict_pen)

                    self.tracker.add_value("phi_values", strict_phi_hist)
                    self.tracker.add_value("phi_load_cpu", strict_metrics.get("phi_load_cpu", []))
                    self.tracker.add_value("phi_load_memory", strict_metrics.get("phi_load_memory", []))
                    self.tracker.add_value("phi_deviation_cpu", strict_metrics.get("phi_deviation_cpu", []))
                    self.tracker.add_value("phi_deviation_memory", strict_metrics.get("phi_deviation_memory", []))
                    self.tracker.add_value("tasks_placed", int(strict_metrics.get("tasks_placed", 0)))
                    self.tracker.add_value(
                        "failures_deadline_mem_transfer",
                        strict_metrics.get("failures_deadline_mem_transfer", [0, 0, 0]),
                    )
                    self.tracker.add_value("rewards", strict_metrics.get("rewards", []))
                    self.tracker.add_value("chosen_nodes", strict_metrics.get("chosen_nodes", []))
                    self.tracker.add_value("constraints", strict_metrics.get("constraints", []))
                    self.tracker.add_value("penalties_unscaled", strict_metrics.get("penalties_unscaled", []))
                    self.tracker.add_value("penalties", strict_pen_hist)
                    logged_strict = True
                    LOG.info(
                        "STRICT_TEST episode=%d phi=%.6f penalty=%.6f tasks_placed=%d failures=%s",
                        training_episode, strict_phi, strict_pen,
                        int(strict_metrics.get("tasks_placed", 0)),
                        strict_metrics.get("failures_deadline_mem_transfer", [0, 0, 0]),
                    )
                elif avg_phi is not None:
                    # Log training phi when strict test is not performed
                    # This ensures phi_values files are created for plotter.py
                    self.tracker.add_value("phi_values", [avg_phi])
                    self.tracker.add_value("penalties", [avg_pen])

                # Always call end_iteration to ensure files are saved periodically
                self.tracker.end_iteration()

                # ----- Checkpointing -----
                # Track current episode phi (prefer strict).
                _episode_phi_for_ckpt = None
                if isinstance(strict_metrics, dict) and ("phi" in strict_metrics):
                    _episode_phi_for_ckpt = float(strict_metrics["phi"])
                elif self.strict_test_period <= 0 and avg_phi is not None:
                    _episode_phi_for_ckpt = float(avg_phi)

                if self.save_checkpoints:
                    is_last_episode = (training_episode == self.eval_period - 1)
                    checkpoint_period = self._checkpoint_period()
                    period_save = (
                        checkpoint_period > 0
                        and (training_episode + 1) % checkpoint_period == 0
                    )
                    is_new_best = (
                        _episode_phi_for_ckpt is not None
                        and (
                            self._best_ckpt_phi is None
                            or _episode_phi_for_ckpt < self._best_ckpt_phi
                        )
                    )
                    if is_last_episode or period_save or is_new_best:
                        self.save_model(self.checkpoint_dir)
                    if self.save_intermediate_checkpoints and (is_last_episode or period_save or is_new_best):
                        episode_dir = os.path.join(
                            self.checkpoint_dir, "episodes", f"episode_{training_episode:04d}"
                        )
                        self.save_model(episode_dir)
                    if is_new_best:
                        best_dir = os.path.join(self.checkpoint_dir, "best")
                        self.save_model(best_dir)
                        self._best_ckpt_phi = float(_episode_phi_for_ckpt)
                        try:
                            with open(os.path.join(best_dir, "best_metrics.json"), "w", encoding="utf-8") as f:
                                json.dump(
                                    {
                                        "episode": int(training_episode),
                                        "phi": self._best_ckpt_phi,
                                        "source": strict_metrics.get("source", "strict")
                                                  if isinstance(strict_metrics, dict)
                                                  and ("phi" in strict_metrics)
                                                  else "train_avg",
                                        "train_suite": train_suite_name,
                                        "validation_suites": [
                                            str(suite.get("name", ""))
                                            for suite in self.validation_task_suites
                                        ],
                                    },
                                    f,
                                    ensure_ascii=False,
                                    indent=2,
                                )
                        except OSError:
                            LOG.warning("Failed to write best_metrics.json", exc_info=True)
                        LOG.info(
                            "Saved BEST checkpoint episode=%d phi=%.6f to %s",
                            training_episode, self._best_ckpt_phi, best_dir,
                        )

                should_plot = (
                    self.plot_period > 0
                    and (training_episode + 1) % self.plot_period == 0
                    and training_episode > 0
                )
                if should_plot:
                    t0 = time.perf_counter()
                    PhiCalculator.plot_train_validation()
                    plot_sec = time.perf_counter() - t0

                # Update conservatism (prefer strict phi, fallback to avg train phi)
                episode_phi = None
                if isinstance(strict_metrics, dict) and ("phi" in strict_metrics):
                    episode_phi = float(strict_metrics.get("phi", 0.0))
                elif avg_phi is not None:
                    episode_phi = avg_phi
                self._update_conservatism(training_episode, episode_phi)

                if tele:
                    now = time.perf_counter()
                    total_sec = now - ep_start
                    elapsed_sec = now - self._telemetry_start_time
                    LOG.info(
                        "TELEMETRY episode=%d total=%.6f rollout=%.6f update=%.6f metrics=%.6f strict=%.6f plot=%.6f",
                        training_episode, total_sec, rollout_sec, update_sec, metrics_sec, strict_sec, plot_sec
                    )
                    self._append_episode_time(training_episode, elapsed_sec, total_sec)
                    roll = getattr(self, "_last_rollout_telemetry", None)
                    if isinstance(roll, dict):
                        LOG.info(
                            "TELEMETRY_ROLLOUT episode=%d reset=%.6f set_tasks=%.6f domain_state=%.6f domain_infer=%.6f "
                            "select_valid=%.6f hg_state=%.6f hg_infer=%.6f step_send=%.6f step_recv=%.6f bootstrap=%.6f "
                            "loop_steps=%d active_env_steps=%d num_envs=%d num_domains=%d "
                            "prefilter_calls=%d prefilter_skipped=%d prefilter_empty=%d "
                            "prefilter_candidates=%d prefilter_masked=%d prefilter_mask_ratio=%.6f",
                            training_episode,
                            float(roll.get("reset_sec", 0.0)),
                            float(roll.get("set_tasks_sec", 0.0)),
                            float(roll.get("domain_state_sec", 0.0)),
                            float(roll.get("domain_infer_sec", 0.0)),
                            float(roll.get("select_valid_sec", 0.0)),
                            float(roll.get("hg_state_sec", 0.0)),
                            float(roll.get("hg_infer_sec", 0.0)),
                            float(roll.get("step_send_sec", 0.0)),
                            float(roll.get("step_recv_sec", 0.0)),
                            float(roll.get("bootstrap_sec", 0.0)),
                            int(roll.get("loop_steps", 0)),
                            int(roll.get("active_env_steps", 0)),
                            int(roll.get("num_envs", 0)),
                            int(roll.get("num_domains", 0)),
                            int(roll.get("prefilter_calls", 0)),
                            int(roll.get("prefilter_skipped", 0)),
                            int(roll.get("prefilter_empty", 0)),
                            int(roll.get("prefilter_candidates", 0)),
                            int(roll.get("prefilter_masked", 0)),
                            float(roll.get("prefilter_mask_ratio", 0.0)),
                        )

            else:
                # Sequential rollout path (legacy)
                (states, domain_ids, actions, rewards, log_probs, values,
                 last_value, domain_history, hg_action_masks) = result

                self.device = self.train_device
                if self.partial_history_size > 0:
                    self.run_update_partial(
                        rewards, values, last_value, states, actions, log_probs, domain_history, hg_action_masks
                    )
                else:
                    self.run_update_full(
                        rewards, values, last_value, states, actions, log_probs, domain_history, hg_action_masks
                    )

                self._sync_train_to_rollout()

                episode_phi = self._extract_episode_phi()
                self._update_conservatism(training_episode, episode_phi)

                if self.save_checkpoints:
                    is_last_episode = (training_episode == self.eval_period - 1)
                    period_save = (
                        self.plot_period > 0
                        and (training_episode + 1) % self.plot_period == 0
                    )
                    is_new_best = (
                        episode_phi is not None
                        and (
                            self._best_ckpt_phi is None
                            or float(episode_phi) < self._best_ckpt_phi
                        )
                    )
                    if is_last_episode or period_save or is_new_best:
                        self.save_model(self.checkpoint_dir)
                    if is_new_best:
                        best_dir = os.path.join(self.checkpoint_dir, "best")
                        self.save_model(best_dir)
                        self._best_ckpt_phi = float(episode_phi)
                        LOG.info(
                            "Saved BEST checkpoint (sequential path) episode=%d phi=%.6f",
                            training_episode, self._best_ckpt_phi,
                        )

                self.tracker.end_iteration()
                self.env.end_episode()
                PhiCalculator.end_episode()

                if self.plot_period > 0 and (training_episode + 1) % self.plot_period == 0:
                    PhiCalculator.plot_result()

            if (training_episode + 1) % self.epsilon_decrease_period == 0:
                self.eps = max(self.epsilon_min, self.eps - self.epsilon_decrease_value)

        if supports_strict:
            post_ok = self._run_penalty_consistency_check("post")
            if not (pre_ok and post_ok):
                LOG.warning(
                    "!!! PENALTY CONSISTENCY VALIDATION DID NOT PASS (pre=%s post=%s). TRAINING CONTINUES. !!!",
                    pre_ok, post_ok
                )

        self.tracker.flush()

    def compute_actor_loss(self, new_log_probs, old_log_probs, advantages):
        ratio = torch.exp(new_log_probs - old_log_probs)
        pg_loss_1 = - advantages * ratio
        pg_loss_2 = - advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        actor_loss = torch.mean(torch.maximum(pg_loss_1, pg_loss_2))
        return actor_loss

    def _behavior_log_prob(self, probs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Лог-вероятность действия для эпсилон-жадной политики:
        (1-eps) * one_hot(argmax) + eps * Categorical(probs).
        """
        probs_2d = probs if probs.dim() > 1 else probs.unsqueeze(0)
        actions_1d = actions.view(-1)

        greedy_idx = torch.argmax(probs_2d, dim=-1)
        action_prob = probs_2d.gather(-1, actions_1d.unsqueeze(-1)).squeeze(-1)
        greedy_prob = probs_2d.gather(-1, greedy_idx.unsqueeze(-1)).squeeze(-1)

        behavior_prob = torch.where(
            actions_1d == greedy_idx,
            (1.0 - self.eps) + self.eps * greedy_prob,
            self.eps * action_prob,
        )
        log_prob = torch.log(behavior_prob + 1e-8)
        return log_prob if probs.dim() > 1 else log_prob.squeeze(0)

    def get_new_log_prob_and_entropy(self, actor, state, action):
        # training mode: enable dropout
        actor.train()
        if not isinstance(state, torch.Tensor):
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        else:
            state_t = state.to(dtype=torch.float32, device=self.device)

        logits = actor(state_t)

        dist = Categorical(logits=logits)
        probs = dist.probs
        action_t = torch.as_tensor(action, dtype=torch.int64, device=self.device)
        log_prob = self._behavior_log_prob(probs, action_t)
        entropy = dist.entropy()
        return log_prob, entropy

    def compute_losses_and_grads(self, actor, critic, states, actions, returns, advantages, old_log_probs,
                                 action_masks=None):
        # Мягкое приведение к тензорам на нужном device
        if not isinstance(states, torch.Tensor):
            states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        if not isinstance(actions, torch.Tensor):
            actions = torch.as_tensor(actions, dtype=torch.int64, device=self.device)
        if not isinstance(returns, torch.Tensor):
            returns = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        if not isinstance(advantages, torch.Tensor):
            advantages = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        if not isinstance(old_log_probs, torch.Tensor):
            old_log_probs = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)

        # В rollout мы считаем logits в eval() без dropout; сохраняем тот же режим при обновлении,
        # чтобы old_log_probs и new_log_probs относились к одной политике.
        actor.eval()
        critic.eval()
        self.optimizer.zero_grad(set_to_none=True)

        logits = actor(states)
        if action_masks is not None:
            if isinstance(action_masks, torch.Tensor):
                mask_t = action_masks.to(dtype=torch.bool, device=self.device)
            else:
                masks_list = []
                # action_masks может быть массивом с None -> заполняем ones там, где маски нет
                flat_masks = np.asarray(action_masks, dtype=object)
                if flat_masks.ndim == 0:
                    flat_masks = flat_masks[None]
                for m in flat_masks:
                    if m is None:
                        masks_list.append(np.ones(logits.shape[-1], dtype=bool))
                    else:
                        masks_list.append(np.asarray(m, dtype=bool))
                mask_t = torch.as_tensor(np.stack(masks_list), dtype=torch.bool, device=self.device)
            if mask_t.dim() < logits.dim():
                mask_t = mask_t.unsqueeze(0)
            if mask_t.dim() == 2:
                no_valid = ~mask_t.any(dim=-1)
                if torch.any(no_valid):
                    mask_t = mask_t.clone()
                    mask_t[no_valid] = False
                    safe_actions = actions[no_valid].clamp(min=0, max=mask_t.shape[-1] - 1)
                    mask_t[no_valid, safe_actions] = True
            logits = logits.masked_fill(~mask_t, float('-inf'))
        dist = Categorical(logits=logits)
        probs = dist.probs
        new_lp = self._behavior_log_prob(probs, actions)
        entropy = dist.entropy()
        values = critic(states)

        critic_loss = torch.mean((returns - values) ** 2)
        entropy_loss = torch.mean(entropy)
        actor_loss = self.compute_actor_loss(new_lp, old_log_probs, advantages)

        loss = actor_loss - self.entropy_loss_factor * entropy_loss + self.critic_loss_factor * critic_loss

        loss.backward()

        grads = [p.grad for p in actor.parameters()] + [p.grad for p in critic.parameters()]
        return actor_loss, critic_loss, loss, grads

    def apply_grads(self, actor, critic, grads):
        params = list(actor.parameters()) + list(critic.parameters())
        if self.max_grad_norm is not None:
            clip_grad_norm_(params, self.max_grad_norm)
        self.optimizer.step()

    def _apply_lr(self, lr_value: float):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr_value

    def _extract_episode_phi(self):
        """
        Берём последний phi, накопленный окружением за эпизод.
        Возвращает None, если метрика недоступна.
        """
        phi_history = getattr(self.env, "phi_history", None)
        if isinstance(phi_history, (list, tuple)) and len(phi_history) > 0:
            try:
                return float(phi_history[-1])
            except (TypeError, ValueError):
                try:
                    return float(np.asarray(phi_history).reshape(-1)[-1])
                except Exception:
                    return None
        return None

    def _target_phi(self):
        """
        Приоритет: явная greedy_phi_reference -> env._greedy_phi -> лучшая phi за обучение.
        """
        if self.greedy_phi_reference is not None:
            try:
                return float(self.greedy_phi_reference)
            except (TypeError, ValueError):
                return None
        env_greedy = getattr(self.env, "_greedy_phi", None)
        if env_greedy is not None:
            try:
                if isinstance(env_greedy, (list, tuple, np.ndarray)):
                    if len(env_greedy) == 0:
                        return None
                    return float(np.mean(env_greedy))
                return float(env_greedy)
            except Exception:
                return None
        return self.best_phi

    def _update_conservatism(self, episode_idx: int, episode_phi):
        """
        Замедляем обучение, когда вплотную подходим к greedy/best по phi:
        уменьшаем LR, PPO clip и вес энтропии.
        """
        if episode_phi is None:
            return
        if episode_idx < self.conservative_warmup_episodes:
            self._apply_lr(self._base_lr * self.aggressive_lr_multiplier)
            self.clip_param = self._base_clip_param
            self.entropy_loss_factor = self._base_entropy_loss_factor
            return

        if self.best_phi is None or episode_phi < self.best_phi:
            self.best_phi = episode_phi

        target_phi = self._target_phi()
        if target_phi is None:
            return

        denom = abs(target_phi) + 1e-8
        tolerance_window = denom * self.conservative_phi_tolerance
        proximity_raw = 1.0 - max(0.0, episode_phi - target_phi) / (tolerance_window + 1e-8)
        proximity = float(np.clip(proximity_raw, 0.0, 1.0))
        self._conservatism_level = (1.0 - self.conservatism_smoothing) * self._conservatism_level + \
                                   self.conservatism_smoothing * proximity

        lr_mult = self.aggressive_lr_multiplier - \
            (self.aggressive_lr_multiplier - self.conservative_lr_multiplier) * self._conservatism_level
        lr_mult = float(np.clip(lr_mult, self.min_lr_multiplier, self.aggressive_lr_multiplier))
        self._apply_lr(self._base_lr * lr_mult)

        self.clip_param = self._base_clip_param * (
            1.0 - (1.0 - self.conservative_clip_multiplier) * self._conservatism_level
        )
        self.entropy_loss_factor = self._base_entropy_loss_factor * (
            1.0 - (1.0 - self.conservative_entropy_multiplier) * self._conservatism_level
        )
        epochs_scaled = self.epochs * (1.0 - self.epoch_shrink_strength * self._conservatism_level)
        self._adaptive_epochs = max(1, int(round(epochs_scaled)))
        self.eps = max(self.epsilon_min, self._base_eps * (1.0 - 0.8 * self._conservatism_level))

        if self._conservatism_level >= self.freeze_conservatism_level:
            self._apply_lr(self._base_lr * self.min_lr_multiplier)
            self.clip_param = self._base_clip_param * self.conservative_clip_multiplier * 0.5
            self.entropy_loss_factor = self._base_entropy_loss_factor * self.conservative_entropy_multiplier * 0.5
            self._adaptive_epochs = 1

    def act(self, actor, state):
        """
        Works correctly for state.shape == (D,) and for state.shape == (B, D).
        Epsilon-greedy is applied independently for each batch element.
        """
        actor.eval()
        with torch.no_grad():
            state_t = state if isinstance(state, torch.Tensor) else torch.as_tensor(state, dtype=torch.float32)
            state_t = state_t.to(device=self.device, dtype=torch.float32)

            squeeze_out = False
            if state_t.ndim == 1:
                state_t = state_t.unsqueeze(0)
                squeeze_out = True

            logits = actor(state_t)
            logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)

            dist = Categorical(logits=logits)
            # per-sample epsilon-greedy
            batch = logits.shape[0]
            greedy_actions = torch.argmax(logits, dim=-1).to(torch.int64)
            sample_actions = dist.sample().to(torch.int64)

            explore_mask = (torch.rand(batch, device=logits.device) <= float(self.eps))
            actions = torch.where(explore_mask, sample_actions, greedy_actions)

            probs = dist.probs  # (B, A)
            log_probs = self._behavior_log_prob(probs, actions)

            if squeeze_out:
                return actions[0], log_probs[0], probs[0], logits[0]
            return actions, log_probs, probs, logits


    def run_critic(self, critic, state):
        critic.eval()
        with torch.no_grad():
            state_t = state if isinstance(state, torch.Tensor) else torch.as_tensor(state, dtype=torch.float32)
            state_t = state_t.to(device=self.device, dtype=torch.float32)
            return critic(state_t)

    def save_model(self, checkpoint_dir):
        os.makedirs(checkpoint_dir, exist_ok=True)
        torch.save(self.train_hg_actor.state_dict(), checkpoint_dir + '/actor.pt')
        torch.save(self.train_hg_critic.state_dict(), checkpoint_dir + '/critic.pt')
        payload = build_independent_ppo_checkpoint_payload(
            hg_actor=self.train_hg_actor,
            hg_critic=self.train_hg_critic,
            domain_actors=self.train_domain_actors,
            domain_critics=self.train_domain_critics,
            policy_architecture=getattr(self, "policy_architecture", "mlp"),
            message_iterations=int(self.message_iterations),
        )
        torch.save(payload, checkpoint_dir + '/policy.pt')

    def load_model(self, actor_model, critic_model):
        # In the new version we expect a state_dict (PyTorch)
        if isinstance(actor_model, dict):
            self.train_hg_actor.load_state_dict(actor_model)
        if isinstance(critic_model, dict):
            self.train_hg_critic.load_state_dict(critic_model)
        self._sync_train_to_rollout()

    def load_saved_model(self, model_dir):
        payload = load_independent_ppo_policy_payload(model_dir, map_location='cpu')
        if payload is not None:
            hg_actor_state = payload.get("hg_actor")
            hg_critic_state = payload.get("hg_critic")
            domain_actor_states = payload.get("domain_actors") or {}
            domain_critic_states = payload.get("domain_critics") or {}

            def _resolve_domain_key(mapping, requested_key):
                if requested_key in mapping:
                    return requested_key
                for raw_key in mapping:
                    if str(raw_key) == str(requested_key):
                        return raw_key
                return None

            if isinstance(hg_actor_state, dict):
                self.train_hg_actor.load_state_dict(hg_actor_state)
            if isinstance(hg_critic_state, dict):
                self.train_hg_critic.load_state_dict(hg_critic_state)
            for domain_id in self.train_domain_actors.keys():
                actor_state_key = _resolve_domain_key(domain_actor_states, domain_id)
                if actor_state_key is None:
                    continue
                self.train_domain_actors[domain_id].load_state_dict(domain_actor_states[actor_state_key])
            for domain_id in self.train_domain_critics.keys():
                critic_state_key = _resolve_domain_key(domain_critic_states, domain_id)
                if critic_state_key is None:
                    continue
                self.train_domain_critics[domain_id].load_state_dict(domain_critic_states[critic_state_key])
        else:
            self.train_hg_actor.load_state_dict(torch.load(model_dir + '/actor.pt', map_location='cpu'))
            self.train_hg_critic.load_state_dict(torch.load(model_dir + '/critic.pt', map_location='cpu'))
        self._sync_train_to_rollout()
        self.model_dir = model_dir
        self.reload_model = True

    def write_eval_results(self, step, value):
        csv_dir = os.path.join('./notebooks/logs', self.experiment_identifier)
        if not os.path.exists(csv_dir):
            os.makedirs(csv_dir)
        with open(csv_dir + '/results.csv', "a") as csv_file:
            writer = csv.writer(csv_file, delimiter=',')
            writer.writerow([step, value])

    def set_experiment_identifier(self, only_eval):
        mode = 'eval' if only_eval else 'training'

        if mode == 'training':
            # PPOAGENT
            batch = 'batch' + str(self.batch_size)
            gae_lambda = 'gae' + str(self.gae_lambda)
            lr = 'lr' + str(self.optimizer.param_groups[0]['lr'])
            epsilon = 'epsilon' + str(self.optimizer.defaults['eps'])
            clip = 'clip' + str(self.clip_param)
            gamma = 'gamma' + str(self.gamma)
            episodes = 'episodes' + str(self.eval_period)
            epoch = 'epoch' + str(self.epochs)
            greedy_eps = 'greedyeps' + str(self.eps)
            agent_folder = '-'.join((batch, lr, epsilon, gae_lambda, clip, gamma,
                                     episodes, epoch, greedy_eps))

            # ACTOR-CRITIC-ENV
            try:
                state_size = 'size' + str(self.hg_actor.node_state_size)
                iters = 'iters' + str(self.hg_actor.message_iterations)
                aggregation = self.hg_actor.aggregation
            except AttributeError:
                state_size = ''
                iters = ''
                aggregation = ''
            nn_size = 'nnsize' + str(self.hg_actor.final_hidden_layer_size)
            dropout = 'drop' + str(self.hg_actor.dropout_rate)
            activation = self.hg_actor.activation_fn
            base_reward = self.env.base_reward
            reward_comp = self.env.reward_computation
            function_folder = '-'.join((state_size, iters, aggregation, nn_size, dropout, activation,
                                        base_reward, reward_comp))

            self.experiment_identifier = os.path.join(agent_folder, function_folder)

        else:
            model_dir = self.model_dir

            routing = getattr(self.env, "routing", "unknown")
            eval_env_folder = ('-').join([str(routing)])

            # RELOADED MODEL
            env_folder = os.path.join(model_dir.split('/')[3])
            agent_folder = os.path.join(model_dir.split('/')[4])
            function_folder = os.path.join(model_dir.split('/')[5])
            episode = os.path.join(model_dir.split('/')[6])

            self.experiment_identifier = os.path.join(mode, eval_env_folder, env_folder, agent_folder, function_folder,
                                                      episode)
        return self.experiment_identifier

    def _batch_to_device(self, x, dtype):
        """
        Safely and quickly moves a batch to self.device.
        Supports CUDA pinned memory and MPS.
        """
        target_dev = torch.device(self.device)

        if isinstance(x, torch.Tensor):
            # If tensor is already on target device, just cast dtype
            if x.device == target_dev:
                return x.to(dtype=dtype)

            # Transfer logic
            if target_dev.type == 'cuda':
                if x.device.type == 'cpu':
                    return x.pin_memory().to(target_dev, dtype=dtype, non_blocking=True)
                else:
                    return x.to(target_dev, dtype=dtype, non_blocking=True)
            elif target_dev.type == 'mps':
                return x.to(target_dev, dtype=dtype)
            else:
                return x.to(target_dev, dtype=dtype)
        else:
            # If this is a list or numpy array
            t = torch.as_tensor(x)
            if target_dev.type == 'cuda':
                return t.pin_memory().to(target_dev, dtype=dtype, non_blocking=True)
            else:
                return t.to(target_dev, dtype=dtype)

    def close(self):
        vec_env = getattr(self, 'vec_env', None)
        if vec_env is not None:
            vec_env.close()
            self.vec_env = None

    def __del__(self):
        if getattr(self, 'vec_env', None) is not None:
            self.close()


class LegacyGNNPPOAgent(BaseDomainPPOAgent):
    """Old sequential GNN PPO path kept for reference; use GNNPPOAgent below."""
    # little hack to make type hinting work
    def __init__(self,
                 env: GNNDomainEnvironment,
                 *args, **kwargs):
        super().__init__(env, *args, **kwargs)
        self.env = env

    def run_episode(self) -> Any:  # type: ignore[override]
        self.env.reset()
        n_tasks = len(self.env.current_tasks)  # number of horizons in this episode
        hg_state, task = self.env.get_hg_state()

        hg_states = np.zeros((n_tasks, self.number_of_domains *
                              self.hg_actor.num_features), dtype=np.float32)
        hg_domain_ids = np.zeros(n_tasks, dtype=np.float32)
        hg_actions = np.zeros(n_tasks, dtype=np.float32)
        hg_rewards = np.zeros(n_tasks, dtype=np.float32)
        hg_log_probs = np.zeros(n_tasks, dtype=np.float32)
        hg_values = np.zeros(n_tasks + 1, dtype=np.float32)
        hg_probabilities: list = []
        hg_action_masks: list[Optional[np.ndarray]] = [None] * n_tasks

        domain_history = {domain_id: self.prepare_domain_history(n_tasks, domain_id)
                          for domain_id in self.env.domain_ids}

        horizon_number = 0
        while task:
            # choosing domain
            action, log_prob, raw_probs, logits = self.act(self.hg_actor, hg_state)
            # Originally log_prob comes from TF. In the torch version we keep it equivalent:
            # recomputing log_prob from (logits, action) is not a functional change,
            # but a direct backend substitution.
            if log_prob is None:
                dist = Categorical(logits=logits)
                log_prob = dist.log_prob(action)

            value = self.run_critic(self.hg_critic, hg_state)
            action_int = int(action.item())  # chosen domain index
            d_state, domain_id = self.env.step_hg(action_int, task, last=(horizon_number == n_tasks - 1))

            # save data about this action in hyper graph
            hg_probabilities.append(raw_probs)
            hg_states[horizon_number] = hg_state
            hg_domain_ids[horizon_number] = domain_id
            hg_actions[horizon_number] = action.detach().cpu().numpy()
            hg_log_probs[horizon_number] = log_prob.detach().cpu().numpy() if isinstance(log_prob,
                                                                                         torch.Tensor) else float(
                log_prob)
            hg_values[horizon_number] = value.detach().cpu().numpy()[0]
            hg_action_masks[horizon_number] = None  # нет маскировки для GNN-агента в этой ветке

            # choose node within domain
            d_action, d_log_prob, d_raw_probs, d_logits = self.act(self.domain_actors[domain_id], d_state)
            if d_log_prob is None:
                d_dist = Categorical(logits=d_logits)
                d_log_prob = d_dist.log_prob(d_action)

            d_value = self.run_critic(self.domain_critics[domain_id], d_state)
            node_action_int = int(d_action.item())  # chosen node index
            hg_state, task, d_reward = self.env.step_domain(
                domain_id, node_action_int, task, last=(horizon_number == n_tasks - 1)
            )

            # save data about this action in domain graph
            history_tuple = domain_history[domain_id]
            states, actions, rewards, log_probs, values, probabilities, used_flags, masks = history_tuple  # type: ignore[misc]
            probabilities.append(d_raw_probs)
            states[horizon_number] = d_state
            actions[horizon_number] = d_action.detach().cpu().numpy()
            rewards[horizon_number] = d_reward
            hg_rewards[horizon_number] = d_reward  # TODO different reward for domain action? unknown what it should be
            log_probs[horizon_number] = d_log_prob.detach().cpu().numpy()
            values[horizon_number] = d_value.detach().cpu().numpy()[0]
            used_flags[horizon_number] = True
            masks[horizon_number] = None

            horizon_number += 1

        value = self.run_critic(self.hg_critic, hg_state)
        last_value = value.detach().cpu().numpy()[0]

        for domain_id, history in domain_history.items():
            d_state = self.env.get_domain_state(domain_id)
            d_last_value = self.run_critic(self.domain_critics[domain_id], d_state)
            d_values = history[4]  # values array is at index 4
            d_values[-1] = d_last_value.detach().cpu().numpy()[0]

        # self.tracker.add_value('actions', hg_actions)
        # self.tracker.add_value('rewards', hg_rewards)
        # self.tracker.add_value('probabilities', hg_probabilities)
        return hg_states, hg_domain_ids, hg_actions, hg_rewards, hg_log_probs, hg_values, last_value, domain_history, \
            hg_action_masks


class IndependentPPOAgent(BaseDomainPPOAgent):
    policy_architecture = "mlp"

    # little hack to make type hinting work
    def __init__(self,
                 env: IndependentDomainEnvironment,
                 *args, **kwargs):
        super().__init__(env, *args, **kwargs)
        self.env = env

    def prepare_domain_history(self, n_tasks, domain_id):  # type: ignore[override]
        _input_size = getattr(self.domain_actors[domain_id], 'input_size', 1)
        input_size = int(_input_size) if isinstance(_input_size, (int, float)) else 1  # type: ignore[arg-type]
        states = np.zeros((n_tasks, input_size), dtype=np.float32)
        actions = np.zeros(n_tasks, dtype=np.float32)
        rewards = np.zeros(n_tasks, dtype=np.float32)
        log_probs = np.zeros(n_tasks, dtype=np.float32)
        values = np.zeros(n_tasks + 1, dtype=np.float32)
        probabilities: list = []

        used_flags = np.zeros(n_tasks, dtype=bool)
        action_masks: list[Optional[np.ndarray]] = [None] * n_tasks

        return states, actions, rewards, log_probs, values, probabilities, used_flags, action_masks

    def _get_actor_critic_functions(self):
        # Hypergraph (cross-domain) policies and critics
        # Note: get_hyper_graph() and get_domain_graph() return MultiGraph, but Actor/Critic
        # accept any graph type that networkx supports. The type mismatch is intentional.
        self.hg_actor = DomainActor(self.env.get_hyper_graph(), num_features=self.env.hg_num_features)  # type: ignore[arg-type]
        self.hg_actor.build()
        self.domain_actors: dict = {}
        for domain_id in self.env.domain_ids:
            domain_actor = DomainActor(self.env.get_domain_graph(domain_id), num_features=self.env.num_features)  # type: ignore[arg-type]
            domain_actor.build()
            self.domain_actors[domain_id] = domain_actor

        self.hg_critic = DomainCritic(self.env.get_hyper_graph(), num_features=self.env.hg_num_features)  # type: ignore[arg-type]
        self.hg_critic.build()
        self.domain_critics: dict = {}
        for domain_id in self.env.domain_ids:
            domain_critic = DomainCritic(self.env.get_domain_graph(domain_id), num_features=self.env.num_features)  # type: ignore[arg-type]
            domain_critic.build()
            self.domain_critics[domain_id] = domain_critic

    def _check_domain_candidates(self, task, action, log_prob, logits_t, chosen_nodes):
        """
        logits_t: torch.Tensor on self.device, shape [n_domains]
        """
        # working copy for masking (no gradients)
        logits_work = logits_t.detach().clone()

        new_action = action
        new_log_prob = log_prob
        valid_mask = torch.ones_like(logits_work, dtype=torch.bool, device=self.device)

        n = int(logits_work.shape[0])
        for try_num in range(n):
            idx = int(new_action.item()) if isinstance(new_action, torch.Tensor) else int(new_action)
            if self.env.check_domain_candidate_constraints(task, idx, chosen_nodes):
                break
            elif try_num < n - 1:
                logits_work[idx] = float('-inf')
                valid_mask[idx] = False
                new_action, new_log_prob = self.choose_action(logits_work)
            else:
                break
        return new_action, new_log_prob, valid_mask.detach()

    def _check_node_candidates(self, task, action, log_prob, logits_t, domain_id):
        """
        logits_t: torch.Tensor на self.device, форма [n_nodes_in_domain]
        Возвращает: (new_action, new_log_prob, max_frac, avail_bw, valid_mask)
        """
        logits_work = logits_t.detach().clone()

        new_action = action
        new_log_prob = log_prob
        max_frac = None
        avail_bw = None

        n = int(logits_work.shape[0])
        valid_mask = torch.ones_like(logits_work, dtype=torch.bool, device=self.device)

        if not task.splittable:
            for try_num in range(n):
                idx = int(new_action.item()) if isinstance(new_action, torch.Tensor) else int(new_action)
                ok, _, = self.env.check_node_candidate_constraints(task, idx, domain_id)[0:2]
                if ok:
                    max_frac = 1.
                    break
                elif try_num < n - 1:
                    max_frac = 0.
                    logits_work[idx] = float('-inf')
                    valid_mask[idx] = False
                    new_action, new_log_prob = self.choose_action(logits_work)
                else:
                    if max_frac is None:
                        max_frac = 0.
                    break
        else:
            required_frac = min(1.5 / self.env.number_of_domains(), 1.)
            task_alt = get_task_fraction(task, required_frac)
            task_alt.splittable = False

            for try_num in range(n):
                idx = int(new_action.item()) if isinstance(new_action, torch.Tensor) else int(new_action)

                ok = self.env.check_node_candidate_constraints(
                    task_alt, idx, domain_id, bandwidth_fraction=required_frac
                )[0]
                if ok:
                    _, _, max_frac, avail_bw, _ = self.env.check_node_candidate_constraints(
                        task, idx, domain_id
                    )
                    break
                elif try_num < n - 1:
                    max_frac = 0.
                    logits_work[idx] = float('-inf')
                    valid_mask[idx] = False
                    new_action, new_log_prob = self.choose_action(logits_work)
                else:
                    if max_frac is None:
                        max_frac = 0.
                    break

        return new_action, new_log_prob, max_frac, avail_bw, valid_mask.detach()

    def run_episode(self) -> Any:  # type: ignore[override]
        tele = bool(getattr(self, "telemetry_enabled", False))
        # Initialize telemetry variables unconditionally to avoid "possibly unbound" errors
        t_reset = 0.0
        t_set_tasks = 0.0
        t_domain_state = 0.0
        t_domain_infer = 0.0
        t_select_valid = 0.0
        t_hg_state = 0.0
        t_hg_infer = 0.0
        t_step_send = 0.0
        t_step_recv = 0.0
        t_bootstrap = 0.0
        loop_steps = 0
        active_env_steps = 0
        t0 = time.perf_counter()

        # 1. Reset envs and distribute tasks
        if self.vec_env is None:
            return []
        t0 = time.perf_counter()
        self.vec_env.call_all('reset')
        if tele:
            t_reset = time.perf_counter() - t0

        all_tasks = self.env.current_tasks
        n_total_tasks = len(all_tasks)
        if n_total_tasks == 0:
            return []

        # IMPORTANT: each worker gets the FULL task list.
        # This keeps the original formulation (global competition/penalties/transfer),
        # while parallelism yields more on-policy data and batched GPU inference.
        tasks_per_env = [all_tasks for _ in range(self.num_envs)]

        t0 = time.perf_counter()
        self.vec_env.call('set_current_tasks', [[t] for t in tasks_per_env])
        if tele:
            t_set_tasks = time.perf_counter() - t0
        current_tasks = self.vec_env.call_all('get_next_task')

        # 2. Initialize history buffers
        env_buffers: list = []
        for _ in range(self.num_envs):
            n_env_tasks = len(all_tasks)
            if n_env_tasks == 0:
                env_buffers.append(None)
                continue

            _hg_input_size = getattr(self.hg_actor, 'input_size', 1)
            hg_input_size = int(_hg_input_size) if isinstance(_hg_input_size, (int, float)) else 1  # type: ignore[arg-type]
            hg_buf = {
                'states': np.zeros((n_env_tasks, hg_input_size), dtype=np.float32),
                'actions': np.zeros(n_env_tasks, dtype=np.float32),
                'rewards': np.zeros(n_env_tasks, dtype=np.float32),
                'log_probs': np.zeros(n_env_tasks, dtype=np.float32),
                'values': np.zeros(n_env_tasks + 1, dtype=np.float32),
                'probs': [],
                'action_masks': [None] * n_env_tasks,
            }
            dom_buf: dict = {}
            for d_id in self.env.domain_ids:
                d_actor = self.domain_actors[d_id]
                _d_input_size = getattr(d_actor, 'input_size', 1)
                d_input_size = int(_d_input_size) if isinstance(_d_input_size, (int, float)) else 1  # type: ignore[arg-type]
                dom_buf[d_id] = {
                    'states': np.zeros((n_env_tasks, d_input_size), dtype=np.float32),
                    'actions': np.zeros(n_env_tasks, dtype=np.float32),
                    'rewards': np.zeros(n_env_tasks, dtype=np.float32),
                    'log_probs': np.zeros(n_env_tasks, dtype=np.float32),
                    'values': np.zeros(n_env_tasks + 1, dtype=np.float32),
                    'probs': [],
                    'action_masks': [None] * n_env_tasks,
                }
            env_buffers.append({'hg': hg_buf, 'domains': dom_buf, 'ptr': 0})

        active_envs = [t is not None for t in current_tasks]

        # 3. Main simulation loop
        while any(active_envs):
            active_idx = [i for i, active in enumerate(active_envs) if active]
            # Safe placeholder for inactive envs
            safe_task_idx = active_idx[0]
            if tele:
                loop_steps += 1
                active_env_steps += len(active_idx)

            chosen_nodes_per_env = [{} for _ in range(self.num_envs)]
            max_fractions_per_env = [{} for _ in range(self.num_envs)]
            available_bw_per_env = [{} for _ in range(self.num_envs)]

            # --- Domain phase ---
            # Get states for all domains in a single IPC call
            args_list = [(current_tasks[i] if active_envs[i] else current_tasks[safe_task_idx],)
                         for i in range(self.num_envs)]
            t0 = time.perf_counter()
            d_states_all = self.vec_env.call('get_domain_states', args_list)
            if tele:
                t_domain_state += time.perf_counter() - t0

            env_to_batch = {env_i: idx for idx, env_i in enumerate(active_idx)}
            safe_batch = 0
            logits_by_env = [[] for _ in range(self.num_envs)]

            for d_idx, domain_id in enumerate(self.env.domain_ids):
                try:
                    active_d_states = np.stack([d_states_all[i][d_idx] for i in active_idx], axis=0).astype(np.float32)
                except ValueError:
                    active_d_states = np.array([d_states_all[i][d_idx] for i in active_idx], dtype=np.float32)
                if active_d_states.ndim == 1:
                    active_d_states = active_d_states.reshape(1, -1)

                # Inference (GPU)
                t0 = time.perf_counter()
                _, _, d_raw_probs, d_logits = self.act(self.domain_actors[domain_id], active_d_states)
                d_values = self.run_critic(self.domain_critics[domain_id], active_d_states)
                if tele:
                    t_domain_infer += time.perf_counter() - t0

                # Record states/values/probs for active envs
                for idx_in_batch, env_i in enumerate(active_idx):
                    ptr = env_buffers[env_i]['ptr']
                    db = env_buffers[env_i]['domains'][domain_id]
                    db['states'][ptr] = active_d_states[idx_in_batch]
                    db['values'][ptr] = d_values[idx_in_batch].detach().cpu().item()
                    db['probs'].append(d_raw_probs[idx_in_batch])

                # Prepare logits for batched selection (use a safe placeholder for inactive envs)
                for env_i in range(self.num_envs):
                    idx_in_batch = env_to_batch.get(env_i, safe_batch)
                    logits_by_env[env_i].append(d_logits[idx_in_batch].detach().cpu().numpy())

            # Select valid nodes for all domains in a single IPC call
            sel_args = []
            for i in range(self.num_envs):
                task = current_tasks[i] if active_envs[i] else current_tasks[safe_task_idx]
                sel_args.append((task, logits_by_env[i], self.eps))
            t0 = time.perf_counter()
            selection_results = self.vec_env.call('select_valid_nodes', sel_args)
            if tele:
                t_select_valid += time.perf_counter() - t0

            # Record results
            for env_i in active_idx:
                res_list = selection_results[env_i]
                ptr = env_buffers[env_i]['ptr']
                for d_idx, domain_id in enumerate(self.env.domain_ids):
                    if len(res_list[d_idx]) == 5:
                        chosen_node, chosen_lp, max_frac, avail_bw, action_mask = res_list[d_idx]
                    else:
                        chosen_node, chosen_lp, max_frac, avail_bw = res_list[d_idx]
                        action_mask = None

                    chosen_nodes_per_env[env_i][domain_id] = chosen_node
                    max_fractions_per_env[env_i][domain_id] = max_frac if max_frac is not None else 0.0
                    available_bw_per_env[env_i][domain_id] = avail_bw if avail_bw is not None else 0.0

                    db = env_buffers[env_i]['domains'][domain_id]
                    db['actions'][ptr] = chosen_node
                    db['log_probs'][ptr] = chosen_lp
                    db['action_masks'][ptr] = action_mask

            # --- Hypergraph phase ---
            hg_args_list = []
            for i in range(self.num_envs):
                if active_envs[i]:
                    hg_args_list.append((current_tasks[i], chosen_nodes_per_env[i], max_fractions_per_env[i]))
                else:
                    hg_args_list.append((current_tasks[safe_task_idx], chosen_nodes_per_env[safe_task_idx],
                                         max_fractions_per_env[safe_task_idx]))

            t0 = time.perf_counter()
            hg_states_all = self.vec_env.call('get_hg_state', hg_args_list)
            if tele:
                t_hg_state += time.perf_counter() - t0
            try:
                active_hg_states = np.stack([hg_states_all[i] for i in active_idx], axis=0).astype(np.float32)
            except ValueError:
                active_hg_states = np.array([hg_states_all[i] for i in active_idx], dtype=np.float32)
            if active_hg_states.ndim == 1:
                active_hg_states = active_hg_states.reshape(1, -1)

            # HG inference (GPU)
            t0 = time.perf_counter()
            hg_actions, hg_log_probs, hg_raw_probs, hg_logits = self.act(self.hg_actor, active_hg_states)
            hg_values = self.run_critic(self.hg_critic, active_hg_states)
            if tele:
                t_hg_infer += time.perf_counter() - t0

            # --- Step phase ---
            t0 = time.perf_counter()
            # Keep the actions/log-probs that were actually executed in env.step(...)
            step_actions = [None] * self.num_envs
            step_log_probs = [None] * self.num_envs
            step_action_masks = [None] * self.num_envs
            for i in range(self.num_envs):
                if active_envs[i]:
                    idx_in_batch = active_idx.index(i)
                    task = current_tasks[i]

                    action_for_step = int(hg_actions[idx_in_batch].item())
                    log_prob_for_step = float(hg_log_probs[idx_in_batch].item())

                    if not task.splittable:
                        # Restore pre-vector behavior: mask invalid HG domains.
                        self.vec_env.remotes[i].send((1, (
                            'select_valid_domain',
                            (
                                task,
                                hg_logits[idx_in_batch].detach().cpu().numpy(),
                                chosen_nodes_per_env[i],
                                float(self.eps),
                                True,
                            ),
                            {}
                        )))
                        sel_res = self.vec_env.remotes[i].recv()
                        self.vec_env._raise_if_worker_error(sel_res)
                        if len(sel_res) == 3:
                            action_for_step, log_prob_for_step, action_mask_for_step = sel_res
                        else:
                            action_for_step, log_prob_for_step = sel_res
                            action_mask_for_step = None

                        fname = 'step'
                        fargs = (int(action_for_step), chosen_nodes_per_env[i], task)
                    else:
                        fname = 'step_split'
                        raw_p = np.array([float(x.detach().cpu().numpy()) for x in hg_raw_probs[idx_in_batch]])
                        fracs = self.env.weights_to_fractions(raw_p, max_fractions_per_env[i])
                        act_vals = list(range(len(hg_logits[idx_in_batch])))
                        fargs = (act_vals, chosen_nodes_per_env[i], task, fracs, available_bw_per_env[i])
                        action_mask_for_step = None

                    step_actions[i] = int(action_for_step)
                    step_log_probs[i] = float(log_prob_for_step)
                    step_action_masks[i] = action_mask_for_step
                    self.vec_env.remotes[i].send((1, (fname, fargs, {'last': False})))  # CMD_CALL=1
            if tele:
                t_step_send = time.perf_counter() - t0

            # Receive step results
            t0 = time.perf_counter()
            for i in range(self.num_envs):
                if active_envs[i]:
                    result = self.vec_env.remotes[i].recv()
                    self.vec_env._raise_if_worker_error(result)
                    reward, next_task = result
                    idx_in_batch = active_idx.index(i)

                    ptr = env_buffers[i]['ptr']
                    hb = env_buffers[i]['hg']
                    hb['states'][ptr] = active_hg_states[idx_in_batch]
                    hb['actions'][ptr] = step_actions[i]
                    hb['rewards'][ptr] = reward
                    hb['log_probs'][ptr] = step_log_probs[i]
                    hb['values'][ptr] = hg_values[idx_in_batch].item()
                    hb['probs'].append(hg_raw_probs[idx_in_batch])
                    hb['action_masks'][ptr] = step_action_masks[i]

                    for d_id in self.env.domain_ids:
                        env_buffers[i]['domains'][d_id]['rewards'][ptr] = reward

                    env_buffers[i]['ptr'] += 1
                    current_tasks[i] = next_task
                    if next_task is None:
                        active_envs[i] = False
            if tele:
                t_step_recv = time.perf_counter() - t0

        # 4. Bootstrap last value
        t0 = time.perf_counter()
        for i in range(self.num_envs):
            if env_buffers[i] is None:
                continue
            ptr = env_buffers[i]['ptr']
            if ptr > 0:
                # Terminal state => bootstrap value = 0
                env_buffers[i]['hg']['values'][ptr] = 0.0
                for d_id in self.env.domain_ids:
                    env_buffers[i]['domains'][d_id]['values'][ptr] = 0.0
        if tele:
            t_bootstrap = time.perf_counter() - t0

        if tele and self.vec_env is not None:
            pre_calls = 0
            pre_skipped = 0
            pre_empty = 0
            pre_candidates = 0
            pre_masked = 0
            try:
                stats_list = self.vec_env.call_all('get_prefilter_stats')
                for st in stats_list:
                    if not isinstance(st, dict):
                        continue
                    pre_calls += int(st.get("calls", 0))
                    pre_skipped += int(st.get("skipped", 0))
                    pre_empty += int(st.get("empty", 0))
                    pre_candidates += int(st.get("candidates", 0))
                    pre_masked += int(st.get("masked", 0))
            except Exception:
                # Telemetry must not break training
                pre_calls = pre_skipped = pre_empty = pre_candidates = pre_masked = 0

            pre_mask_ratio = (pre_masked / pre_candidates) if pre_candidates > 0 else 0.0
            self._last_rollout_telemetry = {
                "reset_sec": t_reset,
                "set_tasks_sec": t_set_tasks,
                "domain_state_sec": t_domain_state,
                "domain_infer_sec": t_domain_infer,
                "select_valid_sec": t_select_valid,
                "hg_state_sec": t_hg_state,
                "hg_infer_sec": t_hg_infer,
                "step_send_sec": t_step_send,
                "step_recv_sec": t_step_recv,
                "bootstrap_sec": t_bootstrap,
                "loop_steps": loop_steps,
                "active_env_steps": active_env_steps,
                "num_envs": int(self.num_envs),
                "num_domains": int(len(self.env.domain_ids)),
                "prefilter_calls": int(pre_calls),
                "prefilter_skipped": int(pre_skipped),
                "prefilter_empty": int(pre_empty),
                "prefilter_candidates": int(pre_candidates),
                "prefilter_masked": int(pre_masked),
                "prefilter_mask_ratio": float(pre_mask_ratio),
            }

        return env_buffers

    def act(self, actor, state):
        return super().act(actor, state)

    def choose_action(self, logits_in):
        if isinstance(logits_in, torch.Tensor):
            logits = logits_in.to(device=self.device, dtype=torch.float32)
        else:
            logits = torch.as_tensor(logits_in, dtype=torch.float32, device=self.device)

        logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
        dist = Categorical(logits=logits)

        greedy_idx = torch.argmax(dist.probs)
        if random.uniform(0, 1) > self.eps:
            action = greedy_idx.to(torch.int64)
        else:
            action = dist.sample().to(torch.int64)

        return action, self._behavior_log_prob(dist.probs, action)


class GNNPPOAgent(IndependentPPOAgent):
    """
    GNN policy with the same rollout, masking, validation and logging path as
    IndependentPPOAgent. The flat independent state is adapted at the model
    boundary, so training/evaluation logic stays identical.
    """

    policy_architecture = "gnn"

    def __init__(self,
                 env: IndependentDomainEnvironment,
                 *args, **kwargs):
        super().__init__(env, *args, **kwargs)
        self.env = env

    def _make_graph_actor(self, graph, per_node_feature_dim: int):
        actor = Actor(
            graph,
            num_actions=1,
            num_features=int(per_node_feature_dim) + 4,
            message_iterations=self.message_iterations,
        )
        wrapped = _FlatStateGraphModel(actor, graph, per_node_feature_dim=per_node_feature_dim)
        wrapped.build()
        return wrapped

    def _make_graph_critic(self, graph, per_node_feature_dim: int):
        critic = Critic(
            graph,
            num_features=int(per_node_feature_dim) + 4,
            message_iterations=self.message_iterations,
        )
        wrapped = _FlatStateGraphModel(critic, graph, per_node_feature_dim=per_node_feature_dim)
        wrapped.build()
        return wrapped

    def _get_actor_critic_functions(self):
        self.hg_actor = self._make_graph_actor(
            self.env.get_hyper_graph(),
            per_node_feature_dim=self.env.hg_num_features,
        )
        self.domain_actors: dict = {}
        for domain_id in self.env.domain_ids:
            self.domain_actors[domain_id] = self._make_graph_actor(
                self.env.get_domain_graph(domain_id),
                per_node_feature_dim=self.env.num_features,
            )

        self.hg_critic = self._make_graph_critic(
            self.env.get_hyper_graph(),
            per_node_feature_dim=self.env.hg_num_features,
        )
        self.domain_critics: dict = {}
        for domain_id in self.env.domain_ids:
            self.domain_critics[domain_id] = self._make_graph_critic(
                self.env.get_domain_graph(domain_id),
                per_node_feature_dim=self.env.num_features,
            )


class MockPPOAgent(BaseDomainPPOAgent):
    """
    like IndependentPPOAgent, but actors' choices are constrained by predefined node choices in tasks data.
    used to test the algorithm on deterministic test cases, where node choices are predefined.
    """

    # little hack to make type hinting work
    def __init__(self,
                 env: IndependentDomainEnvironment,
                 *args, **kwargs):
        super().__init__(env, *args, **kwargs)
        self.env = env

    def prepare_domain_history(self, n_tasks, domain_id):  # type: ignore[override]
        _input_size = getattr(self.domain_actors[domain_id], 'input_size', 1)
        input_size = int(_input_size) if isinstance(_input_size, (int, float)) else 1  # type: ignore[arg-type]
        states = np.zeros((n_tasks, input_size), dtype=np.float32)
        actions = np.zeros(n_tasks, dtype=np.float32)
        rewards = np.zeros(n_tasks, dtype=np.float32)
        log_probs = np.zeros(n_tasks, dtype=np.float32)
        values = np.zeros(n_tasks + 1, dtype=np.float32)
        probabilities: list = []
        used_flags = np.zeros(n_tasks, dtype=bool)
        action_masks: list[Optional[np.ndarray]] = [None] * n_tasks

        return states, actions, rewards, log_probs, values, probabilities, used_flags, action_masks

    def _get_actor_critic_functions(self):
        # Note: get_hyper_graph() and get_domain_graph() return MultiGraph, but Actor/Critic
        # accept any graph type that networkx supports. The type mismatch is intentional.
        self.hg_actor = DomainActor(self.env.get_hyper_graph(), num_features=self.env.hg_num_features)  # type: ignore[arg-type]
        self.hg_actor.build()
        self.domain_actors: dict = {}
        for domain_id in self.env.domain_ids:
            domain_actor = DomainActor(self.env.get_domain_graph(domain_id), num_features=self.env.num_features)  # type: ignore[arg-type]
            domain_actor.build()
            self.domain_actors[domain_id] = domain_actor

        self.hg_critic = DomainCritic(self.env.get_hyper_graph(), num_features=self.env.hg_num_features)  # type: ignore[arg-type]
        self.hg_critic.build()
        self.domain_critics: dict = {}
        for domain_id in self.env.domain_ids:
            domain_critic = DomainCritic(self.env.get_domain_graph(domain_id), num_features=self.env.num_features)  # type: ignore[arg-type]
            domain_critic.build()
            self.domain_critics[domain_id] = domain_critic

    def run_episode(self) -> Any:  # type: ignore[override]
        # 1) Reset envs
        if self.vec_env is None:
            return [None] * self.num_envs
        self.vec_env.call_all('reset')

        # 2) Send the SAME full task list to all envs (formulation unchanged)
        tasks = self.env.current_tasks or []
        max_tasks = len(tasks)
        if max_tasks == 0:
            return [None] * self.num_envs

        self.vec_env.call('set_current_tasks', [[tasks] for _ in range(self.num_envs)])
        current_tasks = self.vec_env.call_all('get_next_task')

        # In this formulation, envs must advance in sync on the same task stream
        if any(t is None for t in current_tasks):
            # If this happens, it's either empty tasks or generator desync.
            return [None] * self.num_envs

        # 3) Buffers
        env_buffers = []
        for _ in range(self.num_envs):
            hb = {
                'states': np.zeros((max_tasks, self.hg_actor.input_size), dtype=np.float32),
                'actions': np.zeros((max_tasks,), dtype=np.int64),
                'log_probs': np.zeros((max_tasks,), dtype=np.float32),
                'rewards': np.zeros((max_tasks,), dtype=np.float32),
                'values': np.zeros((max_tasks + 1,), dtype=np.float32),
                'dones': np.zeros((max_tasks,), dtype=np.float32),
                'advantages': np.zeros((max_tasks,), dtype=np.float32),
                'returns': np.zeros((max_tasks,), dtype=np.float32),
                'probs': []
            }
            domain_buffers = {}
            for domain_id in self.env.domain_ids:
                d_actor = self.domain_actors[domain_id]
                domain_buffers[domain_id] = {
                    'states': np.zeros((max_tasks, d_actor.input_size), dtype=np.float32),
                    'actions': np.zeros((max_tasks,), dtype=np.int64),
                    'log_probs': np.zeros((max_tasks,), dtype=np.float32),
                    'rewards': np.zeros((max_tasks,), dtype=np.float32),
                    'values': np.zeros((max_tasks + 1,), dtype=np.float32),
                    'dones': np.zeros((max_tasks,), dtype=np.float32),
                    'advantages': np.zeros((max_tasks,), dtype=np.float32),
                    'returns': np.zeros((max_tasks,), dtype=np.float32),
                    'probs': []
                }

            env_buffers.append({
                'hg': hb,
                'domains': domain_buffers,
                'ptr': 0,
                'last_task': None
            })

        active = True
        while active:
            # All envs must be at the same task index
            if any(t is None for t in current_tasks):
                raise RuntimeError("Vector env desync: один из env закончил задачи раньше других. Это нарушает постановку.")

            ptr0 = env_buffers[0]['ptr']
            if ptr0 >= max_tasks:
                break

            last_flags = [{'last': (env_buffers[i]['ptr'] == max_tasks - 1)} for i in range(self.num_envs)]

            # Determine forced placement (all envs are synced)
            task0 = current_tasks[0]
            forced_domain_id = None
            forced_node = None
            forced_chosen_nodes = {}
            forced_split = {}

            if not getattr(task0, 'splittable', False):
                forced_node = getattr(task0, 'forced_dst_node', '')
                if forced_node:
                    forced_domain_id = self.env.get_node_domain_id(forced_node)
            else:
                forced_map = getattr(task0, 'forced_dst_node_split', {}) or {}
                for node, fraction in forced_map.items():
                    dom_id = self.env.get_node_domain_id(node)
                    forced_split[dom_id] = float(fraction)
                    forced_chosen_nodes[dom_id] = int(node)

            # ---------- DOMAIN PHASE ----------
            chosen_nodes_per_env = [dict() for _ in range(self.num_envs)]
            max_fractions_per_env = [dict() for _ in range(self.num_envs)]
            available_bw_per_env = [dict() for _ in range(self.num_envs)]

            for domain_id in self.env.domain_ids:
                # domain states (parallel in workers)
                d_states_all = self.vec_env.call(
                    'get_domain_state',
                    [(current_tasks[i], domain_id) for i in range(self.num_envs)]
                )
                d_states = np.asarray(d_states_all, dtype=np.float32)

                # logits / probs (batch on GPU/CPU)
                _, _, d_probs, d_logits = self.act(self.domain_actors[domain_id], d_states)

                # critic values (batch)
                with torch.no_grad():
                    d_vals_t = self.domain_critics[domain_id](
                        torch.as_tensor(d_states, dtype=torch.float32, device=self.device)
                    ).squeeze(-1)
                d_vals = d_vals_t.detach().cpu().numpy()

                # select a valid node INSIDE env (constraints checked there)
                logits_np = d_logits.detach().cpu().numpy()
                forced_node_idx = None
                if forced_domain_id is not None and domain_id == forced_domain_id and forced_node is not None:
                    forced_node_idx = self.env.get_node_idx_in_domain(str(forced_node), domain_id)
                elif getattr(task0, 'splittable', False) and domain_id in forced_chosen_nodes:
                    forced_node_idx = self.env.get_node_idx_in_domain(forced_chosen_nodes[domain_id], domain_id)
                if forced_node_idx is not None:
                    masked = np.full_like(logits_np, -1e9)
                    masked[:, forced_node_idx] = logits_np[:, forced_node_idx]
                    logits_np = masked

                sel_res = self.vec_env.call(
                    'select_valid_node',
                    [(current_tasks[i], logits_np[i], domain_id, float(self.eps)) for i in range(self.num_envs)]
                )

                for i in range(self.num_envs):
                    ptr = env_buffers[i]['ptr']
                    b = env_buffers[i]['domains'][domain_id]

                    chosen_node, chosen_lp, max_frac, avail_bw = sel_res[i]

                    chosen_nodes_per_env[i][domain_id] = int(chosen_node)
                    max_fractions_per_env[i][domain_id] = float(max_frac)
                    available_bw_per_env[i][domain_id] = int(avail_bw)

                    b['states'][ptr] = d_states[i]
                    b['actions'][ptr] = int(chosen_node)
                    b['log_probs'][ptr] = float(chosen_lp)
                    b['values'][ptr] = float(d_vals[i])
                    b['probs'].append(d_probs[i].detach().cpu().numpy().astype(float).tolist())

            # ---------- HG PHASE ----------
            hg_states_all = self.vec_env.call(
                'get_hg_state',
                [(current_tasks[i], chosen_nodes_per_env[i], max_fractions_per_env[i]) for i in range(self.num_envs)]
            )
            hg_states = np.asarray(hg_states_all, dtype=np.float32)

            hg_actions, hg_log_probs, hg_probs, hg_logits = self.act(self.hg_actor, hg_states)

            # Enforce forced domain if needed
            if forced_domain_id is not None:
                forced_idx = self.env.get_domain_idx(forced_domain_id)
                mask = torch.zeros_like(hg_logits, dtype=torch.bool, device=hg_logits.device)
                mask[:, forced_idx] = True
                masked_logits = hg_logits.masked_fill(~mask, float('-inf'))
                dist = Categorical(logits=masked_logits)
                probs_masked = dist.probs
                batch = masked_logits.shape[0]
                greedy_actions = torch.argmax(masked_logits, dim=-1).to(torch.int64)
                sample_actions = dist.sample().to(torch.int64)
                explore_mask = (torch.rand(batch, device=masked_logits.device) <= float(self.eps))
                hg_actions = torch.where(explore_mask, sample_actions, greedy_actions)
                hg_log_probs = self._behavior_log_prob(probs_masked, hg_actions)
                hg_probs = probs_masked
            elif getattr(task0, 'splittable', False) and forced_chosen_nodes:
                forced_idxs = [self.env.get_domain_idx(dom_id) for dom_id in forced_chosen_nodes.keys()]
                mask = torch.zeros_like(hg_logits, dtype=torch.bool, device=hg_logits.device)
                for idx in forced_idxs:
                    mask[:, idx] = True
                masked_logits = hg_logits.masked_fill(~mask, float('-inf'))
                dist = Categorical(logits=masked_logits)
                probs_masked = dist.probs
                batch = masked_logits.shape[0]
                greedy_actions = torch.argmax(masked_logits, dim=-1).to(torch.int64)
                sample_actions = dist.sample().to(torch.int64)
                explore_mask = (torch.rand(batch, device=masked_logits.device) <= float(self.eps))
                hg_actions = torch.where(explore_mask, sample_actions, greedy_actions)
                hg_log_probs = self._behavior_log_prob(probs_masked, hg_actions)
                hg_probs = probs_masked

            with torch.no_grad():
                hg_vals_t = self.hg_critic(torch.as_tensor(hg_states, dtype=torch.float32, device=self.device)).squeeze(-1)
            hg_vals = hg_vals_t.detach().cpu().numpy()

            hg_actions_np = hg_actions.detach().cpu().numpy().astype(np.int64)
            hg_log_probs_np = hg_log_probs.detach().cpu().numpy().astype(np.float32)
            hg_probs_np = hg_probs.detach().cpu().numpy().astype(np.float32)

            for i in range(self.num_envs):
                ptr = env_buffers[i]['ptr']
                hb = env_buffers[i]['hg']
                env_buffers[i]['last_task'] = current_tasks[i]

                hb['states'][ptr] = hg_states[i]
                hb['actions'][ptr] = int(hg_actions_np[i])
                hb['log_probs'][ptr] = float(hg_log_probs_np[i])
                hb['values'][ptr] = float(hg_vals[i])
                hb['probs'].append(hg_probs_np[i].astype(float).tolist())

            # ---------- STEP ----------
            # In this formulation tasks are synced, so splittable is the same for all
            is_splittable = bool(getattr(current_tasks[0], 'splittable', False))
            if any(bool(getattr(t, 'splittable', False)) != is_splittable for t in current_tasks):
                raise RuntimeError("Vector env desync: разные типы задач (splittable) на одном шаге.")

            if not is_splittable:
                step_res = self.vec_env.call(
                    'step',
                    [(int(hg_actions_np[i]), chosen_nodes_per_env[i], current_tasks[i]) for i in range(self.num_envs)],
                    kwargs_list=last_flags
                )
            else:
                dom_seq = self.env.domain_ids
                act_vals = list(range(len(dom_seq)))

                step_args = []
                for i in range(self.num_envs):
                    if forced_split:
                        fracs = [forced_split.get(d, 0.0) for d in dom_seq]
                    else:
                        fracs = self.env.weights_to_fractions(hg_probs_np[i], max_fractions_per_env[i])
                    step_args.append((act_vals, chosen_nodes_per_env[i], current_tasks[i], fracs, available_bw_per_env[i]))

                step_res = self.vec_env.call('step_split', step_args, kwargs_list=last_flags)

            # apply step results
            for i in range(self.num_envs):
                reward, next_task = step_res[i]
                ptr = env_buffers[i]['ptr']
                hb = env_buffers[i]['hg']

                hb['rewards'][ptr] = float(reward)
                done = 1.0 if (next_task is None) else 0.0
                hb['dones'][ptr] = done

                for domain_id in self.env.domain_ids:
                    db = env_buffers[i]['domains'][domain_id]
                    db['rewards'][ptr] = float(reward)
                    db['dones'][ptr] = done

                env_buffers[i]['ptr'] += 1
                current_tasks[i] = next_task

            active = (current_tasks[0] is not None)

        # 4) Bootstrap value at terminal = 0 (correct for terminal state)
        for i in range(self.num_envs):
            ptr = env_buffers[i]['ptr']
            if ptr == 0:
                continue

            env_buffers[i]['hg']['values'][ptr] = 0.0
            for domain_id in self.env.domain_ids:
                env_buffers[i]['domains'][domain_id]['values'][ptr] = 0.0

            hb = env_buffers[i]['hg']
            hb_returns, hb_advantages = self.gae_estimation_full(
                hb['rewards'][:ptr], hb['values'][:ptr], hb['values'][ptr]
            )
            hb['advantages'][:ptr] = hb_advantages
            hb['returns'][:ptr] = hb_returns

            for domain_id in self.env.domain_ids:
                db = env_buffers[i]['domains'][domain_id]
                db_returns, db_advantages = self.gae_estimation_full(
                    db['rewards'][:ptr], db['values'][:ptr], db['values'][ptr]
                )
                db['advantages'][:ptr] = db_advantages
                db['returns'][:ptr] = db_returns

        return env_buffers

    def act(self, actor, state):
        return super().act(actor, state)

    def choose_action(self, logits_in):
        if isinstance(logits_in, torch.Tensor):
            logits = logits_in.to(device=self.device, dtype=torch.float32)
        else:
            logits = torch.as_tensor(logits_in, dtype=torch.float32, device=self.device)

        logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
        dist = Categorical(logits=logits)

        greedy_idx = torch.argmax(dist.probs)
        if random.uniform(0, 1) > self.eps:
            action = greedy_idx.to(torch.int64)
        else:
            action = dist.sample().to(torch.int64)

        return action, self._behavior_log_prob(dist.probs, action)
