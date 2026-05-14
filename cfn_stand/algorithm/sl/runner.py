from __future__ import annotations

import copy
import json
import os
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from cfn_stand.algorithm.mate.environment.domain_environment import IndependentDomainEnvironment as Environment
from cfn_stand.algorithm.sl.dataset import SupervisedReplayBuffer
from cfn_stand.algorithm.sl.models import SupervisedPolicy
from cfn_stand.algorithm.sl.teacher import GreedyTeacher, RLCheckpointTeacher, SLCheckpointTeacher
from cfn_stand.config import Config
from cfn_stand.data_structures.tasks import Tasks
from cfn_stand.history import HistoryTracker
from cfn_stand.import_utils import dynamic_import
from cfn_stand.resource_manager import ResourceManager

from logging import getLogger

LOG = getLogger(__name__)


@dataclass
class PolicyDecision:
    chosen_nodes: dict[Any, int]
    chosen_node_ids: dict[Any, Any]
    max_fractions: dict[Any, float]
    available_bandwidths: dict[Any, float]
    hg_state: np.ndarray
    hg_action_probs: np.ndarray
    hg_action_index: int | None = None


class SupervisedRunner:
    def __init__(
        self,
        topology_object,
        resource_manager,
        phi_func,
        checkpoint_dir: str,
        save_checkpoints: bool = True,
        reload_model: bool = False,
        model_dir: str | None = None,
        input_dir: str | None = None,
    ):
        config = Config.config()
        if config is None or config.sl is None:
            raise RuntimeError("Config.sl is not defined. Add an 'sl' section to config.yaml.")

        self.config = config
        self.sl_cfg = config.sl
        self.mate_cfg = config.mate
        self._topology_object = copy.deepcopy(topology_object)
        self._main_resource_manager = resource_manager
        self._phi = phi_func
        self.current_tasks: list = []
        self.checkpoint_dir = checkpoint_dir
        self.save_checkpoints = save_checkpoints
        self.input_dir = os.path.abspath(input_dir) if input_dir else None
        self.training_history: list[dict[str, Any]] = []
        self.dataset_history: list[dict[str, Any]] = []
        self.validation_history: list[dict[str, Any]] = []
        self.last_metrics: dict[str, Any] | None = None
        self.best_validation_record: dict[str, Any] | None = None
        self.best_validation_score: float | None = None
        self._epochs_without_improvement = 0
        self.train_task_suites = self._load_task_suites(
            getattr(self.sl_cfg, "train_task_files", []) or []
        )
        self.validation_task_suites = self._load_task_suites(
            getattr(self.sl_cfg, "validation_task_files", []) or []
        )
        self.diagnostic_task_suites = self._load_task_suites(
            getattr(self.sl_cfg, "diagnostic_task_files", []) or []
        )

        self._apply_seed(int(self.sl_cfg.seed))

        self.env = self._build_env(
            resource_manager=self._main_resource_manager,
            topology_object=self._topology_object,
            logging_enabled=True,
        )

        self.policy = SupervisedPolicy(self.env)
        self.device = self._select_device(self.sl_cfg.device_preference)
        self.policy.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=float(self.sl_cfg.learning_rate),
            weight_decay=float(self.sl_cfg.weight_decay),
        )

        if reload_model and model_dir:
            self.load_saved_model(model_dir)

        if self.save_checkpoints:
            os.makedirs(self.checkpoint_dir, exist_ok=True)

    def _apply_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                LOG.warning("Unable to enable torch deterministic algorithms", exc_info=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _select_device(preference: str) -> torch.device:
        pref = (preference or "auto").lower()
        if pref == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if pref == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if pref == "cpu":
            return torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _build_env(self, resource_manager, topology_object, logging_enabled: bool):
        return Environment(
            resource_manager=resource_manager,
            current_topology=topology_object,
            phi_func=self._phi,
            base_reward=self.mate_cfg.reward,
            reward_computation=self.mate_cfg.reward_computation,
            constraints=self.mate_cfg.constraints,
            use_penalty=self.mate_cfg.penalty,
            penalty_type=self.mate_cfg.penalty_type,
            penalty_scaling=self.mate_cfg.penalty_scaling,
            max_time_diff=self.mate_cfg.max_time_diff,
            penalty_to_reward=bool(self.config.phi_calculator.penalty_calculation == "reward"),
            penalty_to_phi=bool(self.config.phi_calculator.penalty_calculation == "phi"),
            phi_calculation_moment=self.mate_cfg.phi_calculation_moment,
            phi_final_interval=self.mate_cfg.phi_final_interval,
            memory_to_states=self.mate_cfg.memory_to_state,
            cpu_to_states=self.mate_cfg.cpu_to_state,
            cpu_deviation_to_states=self.mate_cfg.cpu_deviation_to_state,
            memory_deviation_to_states=self.mate_cfg.memory_deviation_to_state,
            normalize_state=self.mate_cfg.normalize_state,
            reset_normalizers_each_episode=self.mate_cfg.reset_normalizers_each_episode,
            task_cpu_scaling_coef=1000,
            hg_greedy_heuristic="min_load",
            use_less_memory=False,
            logging_enabled=logging_enabled,
        )

    def _make_fresh_env(self, tasks: list, logging_enabled: bool = False):
        path_calculator = dynamic_import(self.config.path_calculator)
        resource_manager = ResourceManager(
            path_calculator,
            max_part_estimation_steps=self.mate_cfg.max_part_estimation_steps,
        )
        topology_copy = copy.deepcopy(self._topology_object)
        resource_manager.initialize_topology(topology_copy)
        env = self._build_env(resource_manager, topology_copy, logging_enabled=logging_enabled)
        env.set_current_tasks(copy.deepcopy(list(tasks)))
        return env

    def _resolve_task_file(self, task_file: str) -> str:
        if os.path.isabs(task_file) and os.path.exists(task_file):
            return task_file

        candidates: list[str] = []
        if self.input_dir:
            candidates.append(os.path.join(self.input_dir, task_file))
        candidates.append(os.path.join(self.checkpoint_dir, task_file))
        candidates.append(os.path.abspath(task_file))

        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(f"Validation task file not found: {task_file}")

    def _load_task_suites(self, task_files: list[str]) -> list[dict[str, Any]]:
        suites: list[dict[str, Any]] = []
        for task_file in task_files:
            resolved_path = self._resolve_task_file(task_file)
            tasks = Tasks(resolved_path).get_all()
            suites.append(
                {
                    "name": os.path.basename(task_file),
                    "path": resolved_path,
                    "tasks": tasks,
                }
            )
        return suites

    def update(self, tasks, checkpoint_dir: str) -> None:
        self.current_tasks = copy.deepcopy(list(tasks))
        self.checkpoint_dir = checkpoint_dir
        if self.save_checkpoints:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.env.set_current_tasks(copy.deepcopy(list(tasks)))

    @staticmethod
    def _domain_sequence(env) -> list[Any]:
        domain_sequence = getattr(env._resource_manager, "domain_sequence", None)
        if domain_sequence:
            return list(domain_sequence)
        return list(env.domain_ids)

    @staticmethod
    def _softmax_np(logits: np.ndarray) -> np.ndarray:
        logits = np.asarray(logits, dtype=np.float64)
        logits = logits - np.max(logits)
        exps = np.exp(logits)
        if exps.sum() <= 0:
            return np.full(len(logits), 1.0 / max(len(logits), 1), dtype=np.float64)
        return exps / exps.sum()

    @staticmethod
    def _action_index_to_node_id(env, domain_id: Any, action_index: int):
        if getattr(env, "state_mode", "sequence") == "sequence":
            seq_index = int(action_index)
        else:
            mapping = env.domain_state_to_sequence.get(domain_id, {})
            seq_index = int(mapping.get(int(action_index), int(action_index)))
        return env._resource_manager.domain_node_sequence(domain_id)[seq_index]

    def _policy_domain_decisions(self, env, task) -> tuple[dict[Any, int], dict[Any, Any], dict[Any, float], dict[Any, float]]:
        chosen_nodes: dict[Any, int] = {}
        chosen_node_ids: dict[Any, Any] = {}
        max_fractions: dict[Any, float] = {}
        available_bandwidths: dict[Any, float] = {}

        self.policy.eval()
        with torch.no_grad():
            for domain_id in self._domain_sequence(env):
                domain_state = env.get_domain_state(task, domain_id)
                logits = self.policy.domain_logits(domain_id, domain_state)
                logits_np = logits.detach().cpu().numpy()
                chosen_node, _, max_frac, avail_bw = env.select_valid_node(
                    task,
                    logits_np,
                    domain_id,
                    eps=0.0,
                )

                chosen_nodes[domain_id] = int(chosen_node)
                chosen_node_ids[domain_id] = self._action_index_to_node_id(env, domain_id, chosen_node)
                max_fractions[domain_id] = float(max_frac or 0.0)
                available_bandwidths[domain_id] = float(avail_bw or 0.0)

        return chosen_nodes, chosen_node_ids, max_fractions, available_bandwidths

    def _student_decision(self, env, task) -> PolicyDecision:
        chosen_nodes, chosen_node_ids, max_fractions, available_bandwidths = self._policy_domain_decisions(env, task)
        hg_state = np.asarray(
            env.get_hg_state(task, chosen_nodes, max_fractions),
            dtype=np.float32,
        )

        self.policy.eval()
        with torch.no_grad():
            hg_logits = self.policy.hg_logits(hg_state)
            hg_logits_np = hg_logits.detach().cpu().numpy()

        if not task.splittable:
            action_index, _ = env.select_valid_domain(
                task,
                hg_logits_np,
                chosen_nodes,
                eps=0.0,
            )
            hg_action_probs = np.zeros(len(self._domain_sequence(env)), dtype=np.float32)
            hg_action_probs[int(action_index)] = 1.0
            hg_action_index = int(action_index)
        else:
            hg_action_probs = self._softmax_np(hg_logits_np).astype(np.float32)
            hg_action_index = None

        return PolicyDecision(
            chosen_nodes=chosen_nodes,
            chosen_node_ids=chosen_node_ids,
            max_fractions=max_fractions,
            available_bandwidths=available_bandwidths,
            hg_state=hg_state,
            hg_action_probs=np.asarray(hg_action_probs, dtype=np.float32),
            hg_action_index=hg_action_index,
        )

    def _advance_env_with_policy(self, env, task, decision: PolicyDecision):
        if not task.splittable:
            action_index = int(decision.hg_action_index if decision.hg_action_index is not None else np.argmax(decision.hg_action_probs))
            _, next_task = env.step(action_index, decision.chosen_nodes, task, last=False)
            return next_task

        fractions = env.weights_to_fractions(decision.hg_action_probs, decision.max_fractions)
        action_values = list(range(len(self._domain_sequence(env))))
        _, next_task = env.step_split(
            action_values,
            decision.chosen_nodes,
            task,
            fractions,
            available_bandwidths=decision.available_bandwidths,
            last=False,
        )
        return next_task

    @staticmethod
    def _choose_hg_action_from_probs(probs: np.ndarray, fallback: int = 0) -> int:
        values = np.asarray(probs, dtype=np.float64)
        if values.size == 0:
            return int(fallback)
        return int(np.argmax(values))

    def _resolve_teacher_model_dir(self, model_dir: str) -> str:
        if not model_dir:
            raise ValueError("Config.sl.teacher_model_dir must be set when teacher_source=rl_checkpoint")
        if os.path.isabs(model_dir) and os.path.isdir(model_dir):
            return model_dir

        candidates: list[str] = []
        if self.input_dir:
            candidates.append(os.path.join(self.input_dir, model_dir))
        candidates.append(os.path.join(self.checkpoint_dir, model_dir))
        candidates.append(os.path.abspath(model_dir))

        for candidate in candidates:
            if os.path.isdir(candidate):
                return candidate
        raise FileNotFoundError(f"Teacher model dir not found: {model_dir}")

    def _make_teacher(self, resource_manager):
        teacher_source = str(getattr(self.sl_cfg, "teacher_source", "greedy")).lower()
        if teacher_source == "greedy":
            return GreedyTeacher(resource_manager)
        if teacher_source == "rl_checkpoint":
            model_dir = self._resolve_teacher_model_dir(str(getattr(self.sl_cfg, "teacher_model_dir", "")))
            return RLCheckpointTeacher(model_dir)
        if teacher_source == "sl_checkpoint":
            model_dir = self._resolve_teacher_model_dir(str(getattr(self.sl_cfg, "teacher_model_dir", "")))
            return SLCheckpointTeacher(model_dir)
        raise ValueError(f"Unsupported teacher_source '{teacher_source}'")

    def _dagger_disagreement_details(
        self,
        task,
        student_decision: PolicyDecision,
        teacher_decision,
    ) -> dict[str, Any]:
        domain_mismatches = 0
        for domain_id, teacher_node in teacher_decision.chosen_nodes.items():
            student_node = student_decision.chosen_nodes.get(domain_id)
            if student_node is None:
                domain_mismatches += 1
                continue
            if int(student_node) != int(teacher_node):
                domain_mismatches += 1

        if task.splittable:
            teacher_probs = np.asarray(teacher_decision.hg_target_probs, dtype=np.float64)
            student_probs = np.asarray(student_decision.hg_action_probs, dtype=np.float64)
            hg_l1 = float(np.abs(student_probs - teacher_probs).mean()) if teacher_probs.size == student_probs.size else 1.0
            hg_disagreement = hg_l1 >= float(self.sl_cfg.dagger_hg_l1_threshold)
        else:
            teacher_action = int(
                teacher_decision.hg_action_index
                if teacher_decision.hg_action_index is not None
                else self._choose_hg_action_from_probs(teacher_decision.hg_target_probs)
            )
            student_action = int(
                student_decision.hg_action_index
                if student_decision.hg_action_index is not None
                else self._choose_hg_action_from_probs(student_decision.hg_action_probs)
            )
            hg_l1 = float(teacher_action != student_action)
            hg_disagreement = teacher_action != student_action

        has_disagreement = domain_mismatches > 0 or bool(hg_disagreement)
        return {
            "domain_mismatches": int(domain_mismatches),
            "hg_l1": float(hg_l1),
            "hg_disagreement": bool(hg_disagreement),
            "has_disagreement": bool(has_disagreement),
        }

    def _dagger_repeat_count(self, disagreement: dict[str, Any]) -> int:
        strategy = str(self.sl_cfg.dagger_sampling_strategy)
        if strategy == "all":
            return 1

        if not disagreement.get("has_disagreement", False):
            return 0 if strategy == "disagreement_only" else 1

        if strategy == "disagreement_only":
            return 1

        if strategy == "prioritized":
            bonus = max(0, int(self.sl_cfg.dagger_priority_bonus))
            return 1 + bonus

        return 1

    def _collect_teacher_demonstrations(self, tasks: list | None = None) -> SupervisedReplayBuffer:
        task_list = self.current_tasks if tasks is None else list(tasks)
        env = self._make_fresh_env(task_list, logging_enabled=False)
        teacher = self._make_teacher(env._resource_manager)
        buffer = SupervisedReplayBuffer(self._domain_sequence(env))

        try:
            env.reset()
            task = env.get_next_task()
            while task:
                domain_states = {
                    domain_id: np.asarray(env.get_domain_state(task, domain_id), dtype=np.float32)
                    for domain_id in self._domain_sequence(env)
                }
                teacher_decision = teacher.build_teacher_decision(env, task)
                hg_state = np.asarray(
                    env.get_hg_state(task, teacher_decision.chosen_nodes, teacher_decision.max_fractions),
                    dtype=np.float32,
                )
                buffer.add(
                    domain_states=domain_states,
                    domain_targets=teacher_decision.chosen_nodes,
                    domain_target_probs=teacher_decision.domain_target_probs,
                    hg_state=hg_state,
                    hg_target_probs=teacher_decision.hg_target_probs,
                    is_split=bool(task.splittable),
                )
                task = teacher.step_env(env, task, teacher_decision)
        finally:
            env.end_episode()

        return buffer

    def evaluate_imitation_on_tasks(self, tasks: list) -> dict[str, Any]:
        buffer = self._collect_teacher_demonstrations(tasks)

        self.policy.eval()
        domain_sum_loss = 0.0
        domain_sum_correct = 0.0
        domain_target_mass = 0.0
        domain_total = 0

        with torch.no_grad():
            for domain_id in buffer.domain_ids:
                states_np, targets_np, target_probs_np = buffer.get_domain_arrays(domain_id)
                if len(targets_np) == 0:
                    continue

                states = torch.as_tensor(states_np, dtype=torch.float32, device=self.device)
                targets = torch.as_tensor(targets_np, dtype=torch.long, device=self.device)
                target_probs = torch.as_tensor(target_probs_np, dtype=torch.float32, device=self.device)
                logits = self.policy.domain_logits(domain_id, states)
                log_probs = F.log_softmax(logits, dim=-1)
                probs = torch.softmax(logits, dim=-1)

                loss_sum = -(target_probs * log_probs).sum()
                correct = (logits.argmax(dim=-1) == targets).sum()
                target_mass = (target_probs * probs).sum(dim=-1).sum()

                domain_sum_loss += float(loss_sum.detach().cpu())
                domain_sum_correct += float(correct.detach().cpu())
                domain_target_mass += float(target_mass.detach().cpu())
                domain_total += int(targets.shape[0])

            hg_states_np, hg_targets_np = buffer.get_hg_arrays()
            hg_loss = 0.0
            hg_target_mass = 0.0
            hg_argmax_accuracy = 0.0
            hg_samples = int(len(hg_targets_np))

            if hg_samples > 0:
                hg_states = torch.as_tensor(hg_states_np, dtype=torch.float32, device=self.device)
                hg_targets = torch.as_tensor(hg_targets_np, dtype=torch.float32, device=self.device)
                hg_logits = self.policy.hg_logits(hg_states)
                hg_log_probs = F.log_softmax(hg_logits, dim=-1)
                hg_probs = torch.softmax(hg_logits, dim=-1)

                hg_loss = float((-(hg_targets * hg_log_probs).sum(dim=-1).mean()).detach().cpu())
                hg_target_mass = float(((hg_targets * hg_probs).sum(dim=-1).mean()).detach().cpu())
                hg_argmax_accuracy = float((hg_logits.argmax(dim=-1) == hg_targets.argmax(dim=-1)).float().mean().detach().cpu())

        domain_loss = domain_sum_loss / max(domain_total, 1)
        domain_accuracy = domain_sum_correct / max(domain_total, 1)
        total_loss = (
            float(self.sl_cfg.domain_loss_weight) * domain_loss
            + float(self.sl_cfg.hg_loss_weight) * hg_loss
        )

        return {
            "samples": int(len(buffer)),
            "split_tasks": int(sum(buffer.split_flags)),
            "non_split_tasks": int(len(buffer.split_flags) - sum(buffer.split_flags)),
            "domain_loss": float(domain_loss),
            "domain_accuracy": float(domain_accuracy),
            "domain_target_mass": float(domain_target_mass / max(domain_total, 1)),
            "hg_loss": float(hg_loss),
            "hg_target_mass": float(hg_target_mass),
            "hg_argmax_accuracy": float(hg_argmax_accuracy),
            "total_loss": float(total_loss),
        }

    def _collect_dagger_demonstrations(self, tasks: list | None = None) -> SupervisedReplayBuffer:
        task_list = self.current_tasks if tasks is None else list(tasks)
        env = self._make_fresh_env(task_list, logging_enabled=False)
        teacher = self._make_teacher(env._resource_manager)
        buffer = SupervisedReplayBuffer(self._domain_sequence(env))
        collection_total = 0
        kept_total = 0
        disagreement_total = 0
        skipped_agreement = 0
        bonus_repeats = 0

        try:
            env.reset()
            task = env.get_next_task()
            while task:
                domain_states = {
                    domain_id: np.asarray(env.get_domain_state(task, domain_id), dtype=np.float32)
                    for domain_id in self._domain_sequence(env)
                }
                student_decision = self._student_decision(env, task)
                teacher_decision = teacher.build_teacher_decision(env, task)
                hg_target_probs = teacher.label_hg_from_candidates(
                    env,
                    task,
                    student_decision.chosen_nodes,
                    {domain_id: student_decision.chosen_node_ids[domain_id] for domain_id in student_decision.chosen_nodes},
                    student_decision.max_fractions,
                )
                disagreement = self._dagger_disagreement_details(task, student_decision, teacher_decision)
                repeat_count = self._dagger_repeat_count(disagreement)
                collection_total += 1
                if disagreement["has_disagreement"]:
                    disagreement_total += 1
                if repeat_count <= 0:
                    skipped_agreement += 1
                    task = self._advance_env_with_policy(env, task, student_decision)
                    continue
                kept_total += 1
                bonus_repeats += max(0, int(repeat_count - 1))
                for _ in range(repeat_count):
                    buffer.add(
                        domain_states=domain_states,
                        domain_targets=teacher_decision.chosen_nodes,
                        domain_target_probs=teacher_decision.domain_target_probs,
                        hg_state=student_decision.hg_state,
                        hg_target_probs=hg_target_probs,
                        is_split=bool(task.splittable),
                    )
                task = self._advance_env_with_policy(env, task, student_decision)
        finally:
            env.end_episode()

        buffer.collection_stats = {
            "collection_total": int(collection_total),
            "kept_total": int(kept_total),
            "disagreement_total": int(disagreement_total),
            "skipped_agreement": int(skipped_agreement),
            "bonus_repeats": int(bonus_repeats),
            "sampling_strategy": str(self.sl_cfg.dagger_sampling_strategy),
        }
        return buffer

    def _training_task_suites(self) -> list[dict[str, Any]]:
        if self.train_task_suites:
            return self.train_task_suites
        return [{"name": "tasks.json", "path": "", "tasks": self.current_tasks}]

    def _collect_teacher_demonstrations_for_training(self) -> SupervisedReplayBuffer:
        aggregate = SupervisedReplayBuffer(self._domain_sequence(self.env))
        suite_stats = []
        for suite in self._training_task_suites():
            buffer = self._collect_teacher_demonstrations(suite["tasks"])
            aggregate.extend(buffer)
            suite_stats.append({"suite": suite["name"], **buffer.stats()})
        aggregate.collection_stats = {"suite_stats": suite_stats}
        return aggregate

    def _collect_dagger_demonstrations_for_training(self) -> SupervisedReplayBuffer:
        aggregate = SupervisedReplayBuffer(self._domain_sequence(self.env))
        suite_stats = []
        for suite in self._training_task_suites():
            buffer = self._collect_dagger_demonstrations(suite["tasks"])
            aggregate.extend(buffer)
            suite_stats.append(
                {
                    "suite": suite["name"],
                    **buffer.stats(),
                    **getattr(buffer, "collection_stats", {}),
                }
            )
        aggregate.collection_stats = {"suite_stats": suite_stats}
        return aggregate

    def _iterate_batches(self, size: int):
        indices = np.arange(size)
        if size > 0:
            np.random.shuffle(indices)
        batch_size = max(1, int(self.sl_cfg.batch_size))
        for start in range(0, size, batch_size):
            yield indices[start:start + batch_size]

    @staticmethod
    def _metric_value(metrics: dict[str, Any], metric_name: str) -> float:
        value = metrics.get(metric_name)
        if isinstance(value, list):
            if not value:
                return 0.0
            value = value[-1]
        if value is None:
            return 0.0
        return float(value)

    def _selection_score(self, metrics: dict[str, Any]) -> float:
        metric_name = str(self.sl_cfg.selection_metric)
        value = self._metric_value(metrics, metric_name)
        if metric_name in ("phi", "penalties", "penalties_unscaled"):
            return -value
        return value

    def _metrics_summary(self, metrics: dict[str, Any]) -> dict[str, Any]:
        return {
            "phi": self._metric_value(metrics, "phi"),
            "tasks_placed": int(metrics.get("tasks_placed", 0)),
            "penalties_unscaled": self._metric_value(metrics, "penalties_unscaled"),
            "penalties": self._metric_value(metrics, "penalties"),
        }

    def _evaluate_task_suite(self, tasks: list) -> dict[str, Any]:
        env = self._make_fresh_env(tasks, logging_enabled=False)
        return self.evaluate_on_env(env)

    def _maybe_evaluate_validation(self, stage: str, epoch: int) -> bool:
        if not self.validation_task_suites:
            return False
        eval_every = max(1, int(self.sl_cfg.evaluate_every_n_epochs))
        if (epoch + 1) % eval_every != 0:
            return False

        suite_records = []
        suite_scores = []
        suite_metric_values = []
        for suite in self.validation_task_suites:
            metrics = self._evaluate_task_suite(suite["tasks"])
            imitation_metrics = self.evaluate_imitation_on_tasks(suite["tasks"])
            selection_metric_value = self._metric_value(metrics, str(self.sl_cfg.selection_metric))
            selection_score = self._selection_score(metrics)
            suite_scores.append(selection_score)
            suite_metric_values.append(selection_metric_value)
            suite_records.append(
                {
                    "name": suite["name"],
                    "path": suite["path"],
                    "score": float(selection_metric_value),
                    "selection_score": float(selection_score),
                    "metrics": self._metrics_summary(metrics),
                    "imitation": imitation_metrics,
                }
            )

        diagnostic_records = []
        for suite in self.diagnostic_task_suites:
            metrics = self._evaluate_task_suite(suite["tasks"])
            imitation_metrics = self.evaluate_imitation_on_tasks(suite["tasks"])
            diagnostic_records.append(
                {
                    "name": suite["name"],
                    "path": suite["path"],
                    "metrics": self._metrics_summary(metrics),
                    "imitation": imitation_metrics,
                }
            )

        mean_score = float(np.mean(suite_metric_values)) if suite_metric_values else float("inf")
        mean_selection_score = float(np.mean(suite_scores)) if suite_scores else float("-inf")
        record = {
            "stage": stage,
            "epoch": int(epoch),
            "selection_metric": str(self.sl_cfg.selection_metric),
            "mean_score": mean_score,
            "mean_selection_score": mean_selection_score,
            "suites": suite_records,
            "diagnostic_suites": diagnostic_records,
        }
        self.validation_history.append(record)

        min_delta = float(self.sl_cfg.early_stopping_min_delta)
        improved = (
            self.best_validation_score is None
            or mean_selection_score > float(self.best_validation_score) + min_delta
        )
        if improved:
            self.best_validation_score = mean_selection_score
            self.best_validation_record = record
            self._epochs_without_improvement = 0
            if bool(self.sl_cfg.keep_best_model):
                self.policy.save(os.path.join(self.checkpoint_dir, "best"))
        else:
            self._epochs_without_improvement += 1

        patience = int(self.sl_cfg.early_stopping_patience)
        return patience > 0 and self._epochs_without_improvement >= patience

    def _train_on_buffer(self, buffer: SupervisedReplayBuffer, epochs: int, stage: str) -> bool:
        if len(buffer) == 0 or epochs <= 0:
            return False

        for epoch in range(epochs):
            self.policy.train()
            domain_loss_value = 0.0
            hg_loss_value = 0.0
            domain_steps = 0
            hg_steps = 0
            label_smoothing = float(self.sl_cfg.label_smoothing)

            for domain_id in buffer.domain_ids:
                states_np, _, target_probs_np = buffer.get_domain_arrays(domain_id)
                for batch_indices in self._iterate_batches(len(target_probs_np)):
                    if len(batch_indices) == 0:
                        continue
                    states = torch.as_tensor(states_np[batch_indices], dtype=torch.float32, device=self.device)
                    target_probs = torch.as_tensor(target_probs_np[batch_indices], dtype=torch.float32, device=self.device)
                    if label_smoothing > 0.0:
                        uniform = torch.full_like(target_probs, 1.0 / target_probs.shape[-1])
                        target_probs = (1.0 - label_smoothing) * target_probs + label_smoothing * uniform

                    self.optimizer.zero_grad(set_to_none=True)
                    logits = self.policy.domain_logits(domain_id, states)
                    log_probs = F.log_softmax(logits, dim=-1)
                    loss = float(self.sl_cfg.domain_loss_weight) * (-(target_probs * log_probs).sum(dim=-1).mean())
                    loss.backward()
                    clip_grad_norm_(self.policy.parameters(), float(self.sl_cfg.gradient_clip_norm))
                    self.optimizer.step()

                    domain_loss_value += float(loss.detach().cpu())
                    domain_steps += 1

            hg_states_np, hg_targets_np = buffer.get_hg_arrays()
            for batch_indices in self._iterate_batches(len(hg_targets_np)):
                if len(batch_indices) == 0:
                    continue
                states = torch.as_tensor(hg_states_np[batch_indices], dtype=torch.float32, device=self.device)
                target_probs = torch.as_tensor(hg_targets_np[batch_indices], dtype=torch.float32, device=self.device)
                if label_smoothing > 0.0:
                    uniform = torch.full_like(target_probs, 1.0 / target_probs.shape[-1])
                    target_probs = (1.0 - label_smoothing) * target_probs + label_smoothing * uniform

                self.optimizer.zero_grad(set_to_none=True)
                logits = self.policy.hg_logits(states)
                log_probs = F.log_softmax(logits, dim=-1)
                loss = float(self.sl_cfg.hg_loss_weight) * (-(target_probs * log_probs).sum(dim=-1).mean())
                loss.backward()
                clip_grad_norm_(self.policy.parameters(), float(self.sl_cfg.gradient_clip_norm))
                self.optimizer.step()

                hg_loss_value += float(loss.detach().cpu())
                hg_steps += 1

            hist_entry = {
                "stage": stage,
                "epoch": int(epoch),
                "domain_loss": domain_loss_value / max(domain_steps, 1),
                "hg_loss": hg_loss_value / max(hg_steps, 1),
                "total_loss": (domain_loss_value / max(domain_steps, 1)) + (hg_loss_value / max(hg_steps, 1)),
                "samples": int(len(buffer)),
            }
            self.training_history.append(hist_entry)
            LOG.info(
                "SL %s epoch=%d domain_loss=%.6f hg_loss=%.6f samples=%d",
                stage,
                epoch,
                hist_entry["domain_loss"],
                hist_entry["hg_loss"],
                len(buffer),
            )

            stopped_early = self._maybe_evaluate_validation(stage, epoch)
            self._maybe_save_intermediate_checkpoint(stage, epoch)
            if stopped_early:
                LOG.info(
                    "SL early stopping triggered at stage=%s epoch=%d by validation metric %s",
                    stage,
                    epoch,
                    self.sl_cfg.selection_metric,
                )
                return True

        return False

    def evaluate_on_env(self, env):
        self.policy.eval()
        env.reset()
        task = env.get_next_task()

        try:
            while task:
                decision = self._student_decision(env, task)
                task = self._advance_env_with_policy(env, task, decision)
            metrics = env.get_episode_metrics()
            return metrics
        finally:
            env.end_episode()

    def _artifact_path(self, filename: str) -> str:
        folder = getattr(HistoryTracker, "_result_folder", self.checkpoint_dir)
        os.makedirs(folder, exist_ok=True)
        return os.path.join(folder, filename)

    def _save_json(self, filename: str, payload: Any) -> None:
        path = self._artifact_path(filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _save_buffer(self, buffer: SupervisedReplayBuffer, filename: str) -> None:
        if not bool(self.sl_cfg.save_datasets):
            return
        path = self._artifact_path(filename)
        buffer.save(path)

    def _reset_stage_early_stopping(self) -> None:
        self._epochs_without_improvement = 0

    def _maybe_save_intermediate_checkpoint(self, stage: str, epoch: int) -> None:
        if not self.save_checkpoints or not bool(getattr(self.sl_cfg, "save_intermediate_checkpoints", False)):
            return
        checkpoint_every = max(1, int(getattr(self.sl_cfg, "checkpoint_every_n_epochs", 1)))
        if (int(epoch) + 1) % checkpoint_every != 0:
            return
        stage_name = str(stage).replace(os.sep, "_")
        target_dir = os.path.join(
            self.checkpoint_dir,
            "intermediate_checkpoints",
            f"{stage_name}_epoch{int(epoch):03d}",
        )
        self.policy.save(target_dir)

    def save_model(self, checkpoint_dir: str | None = None) -> None:
        target_dir = checkpoint_dir or self.checkpoint_dir
        self.policy.save(target_dir)

    def load_saved_model(self, model_dir: str) -> None:
        self.policy.load(model_dir, map_location="cpu")
        self.policy.to(self.device)

    def run_experiment(self) -> None:
        if not self.current_tasks:
            raise RuntimeError("No tasks set for SupervisedRunner. Call update(tasks, checkpoint_dir) first.")

        total_dagger_rounds = int(self.sl_cfg.dagger_rounds)
        aggregate_buffer = self._collect_teacher_demonstrations_for_training()
        self.dataset_history.append(
            {
                "round": 0,
                "source": "teacher",
                "teacher_source": str(getattr(self.sl_cfg, "teacher_source", "greedy")),
                "teacher_label_mode": str(getattr(self.sl_cfg, "teacher_label_mode", "hard")),
                "teacher_model_dir": str(getattr(self.sl_cfg, "teacher_model_dir", "")),
                "teacher_strategy": str(self.sl_cfg.teacher_strategy),
                "teacher_hg_label_mode": str(self.sl_cfg.teacher_hg_label_mode),
                **aggregate_buffer.stats(),
                **getattr(aggregate_buffer, "collection_stats", {}),
            }
        )
        self._save_buffer(aggregate_buffer, "sl_dataset_round0_teacher.pt")
        LOG.info(
            "SL collected teacher dataset: samples=%d split=%d non_split=%d",
            len(aggregate_buffer),
            int(sum(aggregate_buffer.split_flags)),
            int(len(aggregate_buffer.split_flags) - sum(aggregate_buffer.split_flags)),
        )
        self._reset_stage_early_stopping()
        bc_stopped_early = self._train_on_buffer(aggregate_buffer, int(self.sl_cfg.bc_epochs), stage="bc")

        if total_dagger_rounds <= 0:
            LOG.info("SL DAgger is disabled: dagger_rounds=%d", total_dagger_rounds)
        else:
            if bc_stopped_early:
                LOG.info(
                    "SL BC stage stopped early by validation metric %s; continuing with %d DAgger rounds",
                    self.sl_cfg.selection_metric,
                    total_dagger_rounds,
                )

            for round_idx in range(1, total_dagger_rounds + 1):
                LOG.info(
                    "SL starting DAgger round %d/%d on current student policy",
                    round_idx,
                    total_dagger_rounds,
                )
                dagger_buffer = self._collect_dagger_demonstrations_for_training()
                aggregate_buffer.extend(dagger_buffer)
                self.dataset_history.append(
                    {
                        "round": round_idx,
                        "source": "dagger",
                        **dagger_buffer.stats(),
                        **getattr(dagger_buffer, "collection_stats", {}),
                    }
                )
                self._save_buffer(dagger_buffer, f"sl_dataset_round{round_idx}_dagger.pt")
                LOG.info(
                    "SL collected DAgger round %d: new_samples=%d aggregate_samples=%d",
                    round_idx,
                    len(dagger_buffer),
                    len(aggregate_buffer),
                )
                self._reset_stage_early_stopping()
                dagger_stopped_early = self._train_on_buffer(
                    aggregate_buffer,
                    int(self.sl_cfg.dagger_epochs),
                    stage=f"dagger_{round_idx}",
                )
                if dagger_stopped_early:
                    LOG.info(
                        "SL DAgger round %d stopped early by validation metric %s; moving to next round",
                        round_idx,
                        self.sl_cfg.selection_metric,
                    )

        if bool(self.sl_cfg.keep_best_model) and self.best_validation_record is not None:
            best_dir = os.path.join(self.checkpoint_dir, "best")
            self.policy.load(best_dir, map_location="cpu")
            self.policy.to(self.device)

        if self.save_checkpoints:
            self.save_model(self.checkpoint_dir)

        self.last_metrics = self.evaluate_on_env(self.env)
        self._save_json("sl_training_history.json", self.training_history)
        self._save_json("sl_dataset_history.json", self.dataset_history)
        self._save_json("sl_validation_history.json", self.validation_history)
        self._save_json("sl_best_validation.json", self.best_validation_record)
        self._save_json("sl_eval_metrics.json", self.last_metrics)
