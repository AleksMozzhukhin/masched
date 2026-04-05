from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from cfn_stand.algorithm.greedy_run import GreedyAlgorithm, _SplitChoice, _get_path_entry
from cfn_stand.config import Config
from cfn_stand.utils import get_task_fraction


@dataclass
class TeacherDecision:
    chosen_nodes: dict[Any, int]
    chosen_node_ids: dict[Any, Any]
    max_fractions: dict[Any, float]
    available_bandwidths: dict[Any, float]
    hg_target_probs: np.ndarray
    hg_action_index: int | None = None


class GreedyTeacher:
    def __init__(self, resource_manager):
        self._greedy = GreedyAlgorithm(
            resource_manager=resource_manager,
            phi_func=lambda *args, **kwargs: 0.0,
            experiment_dir=".",
            model_dir=None,
        )
        cfg = Config.config()
        sl_cfg = getattr(cfg, "sl", None) if cfg is not None else None
        self._strategy = str(getattr(sl_cfg, "teacher_strategy", "greedy"))
        self._top_k = max(1, int(getattr(sl_cfg, "teacher_top_k", 1)))
        self._temperature = max(float(getattr(sl_cfg, "teacher_temperature", 1.0)), 1e-6)
        self._hg_label_mode = str(getattr(sl_cfg, "teacher_hg_label_mode", "hard"))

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

    def _stochastic_enabled(self) -> bool:
        return self._strategy == "stochastic" and self._top_k > 1

    def _sampling_probs(self, scores: list[float]) -> np.ndarray:
        values = np.asarray(scores, dtype=np.float64)
        values = values - np.min(values)
        logits = -values / self._temperature
        logits = logits - np.max(logits)
        probs = np.exp(logits)
        total = float(probs.sum())
        if total <= 0.0:
            return np.full(len(values), 1.0 / max(len(values), 1), dtype=np.float64)
        return probs / total

    def _pick_scored_choice(self, choices: list[Any]) -> Any:
        if not choices:
            return None
        if not self._stochastic_enabled() or len(choices) == 1:
            return choices[0]
        top_choices = choices[: self._top_k]
        probs = self._sampling_probs([float(choice.score) for choice in top_choices])
        chosen_idx = int(np.random.choice(len(top_choices), p=probs))
        return top_choices[chosen_idx]

    def _collect_non_split_candidates(
        self,
        env,
        task,
        raw_domain_id: Any,
        all_paths: dict[Any, Any],
        schedule_cache: Any,
        schedule_cache_key: Any,
    ) -> list[Any]:
        ranked_candidates = self._greedy._rank_candidates(task, all_paths, [raw_domain_id])
        if not ranked_candidates:
            return []

        valid_candidates: list[Any] = []
        fallback = ranked_candidates[0]
        for candidate in ranked_candidates:
            try:
                constraints_met, _, _, _, _ = self._greedy._check_node_candidate_constraints(
                    task,
                    candidate.node_id,
                    all_paths,
                    schedule_cache,
                    schedule_cache_key,
                )
            except Exception:
                continue
            if not constraints_met:
                continue
            valid_candidates.append(candidate)
            if not self._stochastic_enabled() or len(valid_candidates) >= self._top_k:
                break

        return valid_candidates or [fallback]

    def _collect_split_candidates(
        self,
        task,
        raw_domain_id: Any,
        all_paths: dict[Any, Any],
        schedule_cache: Any,
        schedule_cache_key: Any,
    ) -> list[Any]:
        ranked_candidates = self._greedy._rank_candidates(task, all_paths, [raw_domain_id])
        if not ranked_candidates:
            return []

        required_frac = min(1.5 / max(len(self._greedy._domain_sequence()), 1), 1.0)
        task_alt = get_task_fraction(task, required_frac)
        task_alt.splittable = False

        fallback = ranked_candidates[0]
        valid_choices = []
        for candidate in ranked_candidates:
            try:
                constraints_met, _, _, _, _ = self._greedy._check_node_candidate_constraints(
                    task_alt,
                    candidate.node_id,
                    all_paths,
                    schedule_cache,
                    schedule_cache_key,
                    bandwidth_fraction=required_frac,
                )
            except Exception:
                continue

            if not constraints_met:
                continue

            try:
                _, _, max_fraction, available_bandwidth, _ = self._greedy._check_node_candidate_constraints(
                    task,
                    candidate.node_id,
                    all_paths,
                    schedule_cache,
                    schedule_cache_key,
                )
            except Exception:
                max_fraction = 0.0
                available_bandwidth = None

            valid_choices.append(
                _SplitChoice(
                    domain_id=candidate.domain_id,
                    node_id=candidate.node_id,
                    score=float(candidate.score),
                    max_fraction=float(max_fraction or 0.0),
                    available_bandwidth=available_bandwidth,
                )
            )
            if not self._stochastic_enabled() or len(valid_choices) >= self._top_k:
                break

        if valid_choices:
            return valid_choices

        return [
            _SplitChoice(
                domain_id=fallback.domain_id,
                node_id=fallback.node_id,
                score=float(fallback.score),
                max_fraction=0.0,
                available_bandwidth=None,
            )
        ]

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
                choices = self._collect_split_candidates(
                    task,
                    raw_domain_id,
                    all_paths,
                    schedule_cache,
                    schedule_cache_key,
                )
                choice = self._pick_scored_choice(choices)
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
                choices = self._collect_non_split_candidates(
                    env,
                    task,
                    raw_domain_id,
                    all_paths,
                    schedule_cache,
                    schedule_cache_key,
                )
                choice = self._pick_scored_choice(choices)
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

    def _build_non_split_hg_target_probs(
        self,
        env,
        task,
        chosen_nodes: dict[Any, int],
        chosen_node_ids: dict[Any, Any],
    ) -> np.ndarray:
        domain_sequence = self._raw_domain_ids(env)
        all_paths = getattr(env, "all_paths", {}) or {}
        domain_order = sorted(domain_sequence, key=lambda domain_id: (self._greedy._domain_load(domain_id), str(domain_id)))
        domain_rank = {domain_id: idx for idx, domain_id in enumerate(domain_order)}
        entries = []

        for domain_id in domain_sequence:
            node_id = chosen_node_ids[domain_id]
            domain_graph = env._resource_manager.get_domain_graph(domain_id)
            transfer_time, _ = _get_path_entry(all_paths, node_id)
            path_penalty = 0.0 if transfer_time is not None else 1e6
            score = self._greedy._score_node(domain_graph, node_id) + path_penalty

            try:
                domain_index = env.get_domain_idx(domain_id)
                constraints_met = env.check_domain_candidate_constraints(task, domain_index, chosen_nodes)
            except Exception:
                constraints_met = False

            entries.append(
                {
                    "domain_id": domain_id,
                    "score": float(score),
                    "rank": int(domain_rank.get(domain_id, len(domain_rank))),
                    "valid": bool(constraints_met),
                }
            )

        candidate_entries = [entry for entry in entries if entry["valid"]] or entries
        target_probs = np.zeros(len(domain_sequence), dtype=np.float32)

        if self._hg_label_mode == "soft_rank":
            candidate_entries = sorted(candidate_entries, key=lambda entry: (entry["score"], entry["rank"], str(entry["domain_id"])))
            limited = candidate_entries[: self._top_k] if self._stochastic_enabled() else candidate_entries
            probs = self._sampling_probs([float(entry["score"]) for entry in limited])
            for entry, prob in zip(limited, probs):
                target_probs[domain_sequence.index(entry["domain_id"])] = float(prob)
            return target_probs

        best_entry = min(candidate_entries, key=lambda entry: (entry["score"], entry["rank"], str(entry["domain_id"])))
        if self._stochastic_enabled():
            limited = sorted(candidate_entries, key=lambda entry: (entry["score"], entry["rank"], str(entry["domain_id"])))[: self._top_k]
            probs = self._sampling_probs([float(entry["score"]) for entry in limited])
            sampled_idx = int(np.random.choice(len(limited), p=probs))
            best_entry = limited[sampled_idx]
        target_probs[domain_sequence.index(best_entry["domain_id"])] = 1.0
        return target_probs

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

        return self._build_non_split_hg_target_probs(env, task, chosen_nodes, chosen_node_ids)

    def build_teacher_decision(self, env, task) -> TeacherDecision:
        chosen_nodes, chosen_node_ids, max_fractions, available_bandwidths = self.choose_domain_candidates(env, task)
        hg_target_probs = self.label_hg_from_candidates(
            env,
            task,
            chosen_nodes,
            chosen_node_ids,
            max_fractions,
        )
        hg_action_index = None
        if not task.splittable:
            if self._stochastic_enabled() and self._hg_label_mode == "soft_rank":
                probs = np.asarray(hg_target_probs, dtype=np.float64)
                if probs.sum() > 0:
                    probs = probs / probs.sum()
                    hg_action_index = int(np.random.choice(len(probs), p=probs))
                else:
                    hg_action_index = int(np.argmax(hg_target_probs))
            else:
                hg_action_index = int(np.argmax(hg_target_probs))
        return TeacherDecision(
            chosen_nodes=chosen_nodes,
            chosen_node_ids=chosen_node_ids,
            max_fractions=max_fractions,
            available_bandwidths=available_bandwidths,
            hg_target_probs=hg_target_probs,
            hg_action_index=hg_action_index,
        )

    def step_env(self, env, task, decision: TeacherDecision):
        if not task.splittable:
            action_index = int(decision.hg_action_index if decision.hg_action_index is not None else np.argmax(decision.hg_target_probs))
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
