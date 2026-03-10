from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from cfn_stand.algorithm.greedy_run import GreedyAlgorithm, _get_path_entry


@dataclass
class TeacherDecision:
    chosen_nodes: dict[Any, int]
    chosen_node_ids: dict[Any, Any]
    max_fractions: dict[Any, float]
    available_bandwidths: dict[Any, float]
    hg_target_probs: np.ndarray


class GreedyTeacher:
    def __init__(self, resource_manager):
        self._greedy = GreedyAlgorithm(
            resource_manager=resource_manager,
            phi_func=lambda *args, **kwargs: 0.0,
            experiment_dir=".",
            model_dir=None,
        )

    @staticmethod
    def _raw_domain_ids(env) -> list[Any]:
        domain_sequence = getattr(env._resource_manager, "domain_sequence", None)
        if domain_sequence:
            return list(domain_sequence)
        return list(env.domain_ids)

    @staticmethod
    def _action_index_to_node_id(env, domain_id: Any, action_index: int) -> Any:
        if getattr(env, "state_mode", "sequence") == "sequence":
            seq_index = int(action_index)
        else:
            mapping = env.domain_state_to_sequence.get(domain_id, {})
            seq_index = int(mapping.get(int(action_index), int(action_index)))
        return env._resource_manager.domain_node_sequence(domain_id)[seq_index]

    @staticmethod
    def _node_id_to_action_index(env, domain_id: Any, node_id: Any) -> int:
        seq_index = env.get_node_idx_in_domain(node_id, domain_id)
        if seq_index is None:
            return 0
        if getattr(env, "state_mode", "sequence") == "sequence":
            return int(seq_index)

        mapping = env.domain_state_to_sequence.get(domain_id, {})
        for state_index, mapped_seq_index in mapping.items():
            if int(mapped_seq_index) == int(seq_index):
                return int(state_index)
        return int(seq_index)

    def choose_domain_candidates(self, env, task) -> tuple[dict[Any, int], dict[Any, Any], dict[Any, float], dict[Any, float]]:
        all_paths = getattr(env, "all_paths", {}) or {}
        schedule_cache = getattr(env, "_schedule_cache", None)
        schedule_cache_key = getattr(env, "_schedule_cache_key", None)

        chosen_nodes: dict[Any, int] = {}
        chosen_node_ids: dict[Any, Any] = {}
        max_fractions: dict[Any, float] = {}
        available_bandwidths: dict[Any, float] = {}

        for raw_domain_id in self._raw_domain_ids(env):
            if task.splittable:
                choice = self._greedy._select_split_candidate_for_domain(
                    task,
                    raw_domain_id,
                    all_paths,
                    schedule_cache,
                    schedule_cache_key,
                )
                if choice is None:
                    node_id = env._resource_manager.domain_node_sequence(raw_domain_id)[0]
                    max_fraction = 0.0
                    available_bandwidth = 0.0
                else:
                    node_id = choice.node_id
                    max_fraction = float(choice.max_fraction)
                    if choice.available_bandwidth is None:
                        _, path = _get_path_entry(all_paths, node_id)
                        available_bandwidth = float(env._resource_manager.calculate_available_bandwidth(path))
                    else:
                        available_bandwidth = float(choice.available_bandwidth)
            else:
                ranked_candidates = self._greedy._rank_candidates(task, all_paths, [raw_domain_id])
                choice = self._greedy._select_non_split_candidate(
                    task,
                    ranked_candidates,
                    all_paths,
                    schedule_cache,
                    schedule_cache_key,
                )
                if choice is None:
                    node_id = env._resource_manager.domain_node_sequence(raw_domain_id)[0]
                else:
                    node_id = choice.node_id
                max_fraction = 1.0
                _, path = _get_path_entry(all_paths, node_id)
                available_bandwidth = float(env._resource_manager.calculate_available_bandwidth(path))

            chosen_nodes[raw_domain_id] = self._node_id_to_action_index(env, raw_domain_id, node_id)
            chosen_node_ids[raw_domain_id] = node_id
            max_fractions[raw_domain_id] = float(max_fraction)
            available_bandwidths[raw_domain_id] = float(available_bandwidth)

        return chosen_nodes, chosen_node_ids, max_fractions, available_bandwidths

    def label_hg_from_candidates(
        self,
        env,
        task,
        chosen_nodes: dict[Any, int],
        chosen_node_ids: dict[Any, Any],
        max_fractions: dict[Any, float],
    ) -> np.ndarray:
        domain_sequence = self._raw_domain_ids(env)

        if task.splittable:
            raw_weights = np.asarray(
                [max(0.0, float(max_fractions.get(domain_id, 0.0))) for domain_id in domain_sequence],
                dtype=np.float64,
            )
            if raw_weights.sum() > 0:
                max_fractions_dict = {domain_id: float(max_fractions.get(domain_id, 0.0)) for domain_id in domain_sequence}
                fractions = env.weights_to_fractions(raw_weights, max_fractions_dict)
                if fractions is not None:
                    return np.asarray(fractions, dtype=np.float32)
                return np.asarray(raw_weights / raw_weights.sum(), dtype=np.float32)
            return np.full(len(domain_sequence), 1.0 / max(len(domain_sequence), 1), dtype=np.float32)

        all_paths = getattr(env, "all_paths", {}) or {}
        domain_order = sorted(domain_sequence, key=lambda domain_id: (self._greedy._domain_load(domain_id), str(domain_id)))
        domain_rank = {domain_id: idx for idx, domain_id in enumerate(domain_order)}
        best_valid = None
        best_fallback = None

        for domain_id in domain_sequence:
            node_id = chosen_node_ids[domain_id]
            domain_graph = env._resource_manager.get_domain_graph(domain_id)
            transfer_time, _ = _get_path_entry(all_paths, node_id)
            path_penalty = 0.0 if transfer_time is not None else 1e6
            score = self._greedy._score_node(domain_graph, node_id) + path_penalty
            rank_tuple = (float(score), int(domain_rank.get(domain_id, len(domain_rank))), str(node_id), domain_id)

            if best_fallback is None or rank_tuple < best_fallback:
                best_fallback = rank_tuple

            try:
                domain_index = env.get_domain_idx(domain_id)
                constraints_met = env.check_domain_candidate_constraints(task, domain_index, chosen_nodes)
            except Exception:
                constraints_met = False

            if constraints_met and (best_valid is None or rank_tuple < best_valid):
                best_valid = rank_tuple

        chosen_domain_id = (best_valid or best_fallback or (0.0, 0, "", domain_sequence[0]))[3]
        target_probs = np.zeros(len(domain_sequence), dtype=np.float32)
        target_probs[domain_sequence.index(chosen_domain_id)] = 1.0
        return target_probs

    def build_teacher_decision(self, env, task) -> TeacherDecision:
        chosen_nodes, chosen_node_ids, max_fractions, available_bandwidths = self.choose_domain_candidates(env, task)
        hg_target_probs = self.label_hg_from_candidates(
            env,
            task,
            chosen_nodes,
            chosen_node_ids,
            max_fractions,
        )
        return TeacherDecision(
            chosen_nodes=chosen_nodes,
            chosen_node_ids=chosen_node_ids,
            max_fractions=max_fractions,
            available_bandwidths=available_bandwidths,
            hg_target_probs=hg_target_probs,
        )

    def step_env(self, env, task, decision: TeacherDecision):
        if not task.splittable:
            action_index = int(np.argmax(decision.hg_target_probs))
            _, next_task = env.step(action_index, decision.chosen_nodes, task, last=False)
            return next_task

        action_values = list(range(len(self._raw_domain_ids(env))))
        fractions = np.asarray(decision.hg_target_probs, dtype=np.float64)
        if fractions.sum() <= 0:
            fractions_to_use = None
        else:
            fractions_to_use = fractions
        _, next_task = env.step_split(
            action_values,
            decision.chosen_nodes,
            task,
            fractions_to_use,
            available_bandwidths=decision.available_bandwidths,
            last=False,
        )
        return next_task
