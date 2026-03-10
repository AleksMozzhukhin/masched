from __future__ import annotations

import copy
import json
import logging
import os
from dataclasses import dataclass
from math import floor, isinf
from typing import Callable, Optional, Iterable, Tuple, Any

import networkx as nx

from cfn_stand.algorithm.base import BaseAlgorithm
from cfn_stand.config import Config
from cfn_stand.data_structures import Task
from cfn_stand.history import HistoryTracker
from cfn_stand.resource_manager import ResourceManager
from cfn_stand.utils import divide_int, fit_task_fractions, get_task_fraction

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Candidate:
    domain_id: str
    node_id: str
    score: float


@dataclass(frozen=True)
class _SplitChoice:
    domain_id: str
    node_id: str
    score: float
    max_fraction: float
    available_bandwidth: Any


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _iter_real_nodes(g: nx.MultiDiGraph) -> Iterable[str]:
    # many graphs include a service node 'graph_data'
    for n in g.nodes:
        if n == "graph_data":
            continue
        yield n


def _get_path(paths: dict[str, Any], node_id: Any):
    """
    Safely gets the path to node_id from paths, handling possible
    key type differences (str/int).
    """
    if not paths:
        return None

    # direct key match
    if node_id in paths:
        return paths[node_id]

    # try string representation
    node_str = str(node_id)
    if node_str in paths:
        return paths[node_str]

    # if node_id looks like int in a string, try int
    try:
        if isinstance(node_id, str) and node_id.isdigit():
            node_int = int(node_id)
            if node_int in paths:
                return paths[node_int]
    except Exception:
        pass

    return None


def _get_path_entry(all_paths: dict[str, Any], node_id: Any) -> tuple[Any, Any]:
    entry = _get_path(all_paths, node_id)
    if entry is None:
        return None, None
    if isinstance(entry, tuple) and len(entry) == 2:
        return entry
    return None, entry


class GreedyAlgorithm(BaseAlgorithm):
    """
    Greedy baseline scheduler.

    Correctness invariants:
    - does not modify input tasks (does not change task.splittable, etc.)
    - tries to place each task exactly once (no double deploy)
    - penalties/phi use the same penalty_history/resource_history as elsewhere
    """

    def __init__(
        self,
        resource_manager: ResourceManager,
        phi_func: Callable,
        experiment_dir: str,
        model_dir: Optional[str] = None,
    ):
        super().__init__(resource_manager, phi_func, experiment_dir, model_dir)

        cfg = Config.config()
        if cfg is None or cfg.greedy is None:
            raise RuntimeError("Config.greedy is not defined. Check config.yaml -> greedy section.")

        self._alpha = float(cfg.greedy.alpha)
        self._beta = float(cfg.greedy.beta)

        # use the same mate flags as in env/training
        self._use_penalty = bool(cfg.mate.penalty)
        self._penalty_scaling = float(cfg.mate.penalty_scaling)
        self._phi_final_interval = str(cfg.mate.phi_final_interval)
        self._penalty_type = str(cfg.mate.penalty_type)
        if self._penalty_type == "if_placed":
            self._penalty_verbose = False
        elif self._penalty_type in ("constraints", "constraints_verbose", "constraints_verbose_v2", "legacy"):
            self._penalty_verbose = True
        else:
            self._penalty_verbose = True

        # outputs (read by plotter.py via getattr)
        self.placements: list[str] = []
        self.chosen_node_history: list[str] = []
        self.constraints_history: list[int] = []
        self.penalties_unscaled: list[float] = []
        self.phi_history: list[float] = []
        self.final_phi: Optional[float] = None
        self.episode_penalty: float = 0.0

    def _domain_sequence(self) -> list[str]:
        domain_sequence = getattr(self._resource_manager, "domain_sequence", None)
        if domain_sequence:
            return list(domain_sequence)
        return list(self._resource_manager.get_domain_ids())

    def _domain_load(self, domain_id: str) -> float:
        """
        Domain load: alpha * cpu_util + beta * mem_util.
        Use current values at call time (after perform_events(cur_time)).
        """
        g = self._resource_manager.get_domain_graph(domain_id)

        cpu_used = 0.0
        cpu_max = 0.0
        mem_used = 0.0
        mem_max = 0.0

        for n in _iter_real_nodes(g):
            nd = g.nodes[n]
            cpu_used += _safe_float(nd.get("cpu", 0.0))
            cpu_max += max(_safe_float(nd.get("max_cpu", 0.0)), 1e-12)
            mem_used += _safe_float(nd.get("memory", 0.0))
            mem_max += max(_safe_float(nd.get("max_memory", 0.0)), 1e-12)

        return self._alpha * (cpu_used / cpu_max) + self._beta * (mem_used / mem_max)

    def _score_node(self, domain_graph: nx.MultiDiGraph, node_id: str) -> float:
        nd = domain_graph.nodes[node_id]

        cpu_used = _safe_float(nd.get("cpu", nd.get("cpu_used", nd.get("used_cpu", 0.0))))
        mem_used = _safe_float(nd.get("memory", nd.get("mem_used", nd.get("used_memory", 0.0))))

        cpu_max = _safe_float(nd.get("max_cpu", nd.get("cpu_max", nd.get("cpu_capacity", nd.get("cpu_total", 0.0)))))
        mem_max = _safe_float(
            nd.get("max_memory", nd.get("mem_max", nd.get("mem_capacity", nd.get("memory_total", 0.0)))))

        # If capacity is missing, sort by absolute used (deterministic and reasonable)
        if cpu_max <= 0.0:
            cpu_util = cpu_used
        else:
            cpu_util = cpu_used / cpu_max

        if mem_max <= 0.0:
            mem_util = mem_used
        else:
            mem_util = mem_used / mem_max

        return self._alpha * cpu_util + self._beta * mem_util

    def _prefilter_candidate_nodes(
        self,
        task: Task,
        domain_order: list[str],
        all_paths: dict[str, Any],
    ) -> set[str]:
        valid_nodes: set[str] = set()
        global_graph = self._resource_manager.get_global_graph()

        for domain_id in domain_order:
            g = self._resource_manager.get_domain_graph(domain_id)
            for node_id in _iter_real_nodes(g):
                transfer_time, _ = _get_path_entry(all_paths, node_id)
                if transfer_time is None:
                    continue

                max_memory = _safe_float(global_graph.nodes[node_id].get("max_memory", 0.0))
                used_memory = _safe_float(global_graph.nodes[node_id].get("memory", 0.0))
                if (max_memory - (used_memory + float(task.memory))) < 0.0:
                    continue

                valid_nodes.add(node_id)

        return valid_nodes

    def _rank_candidates(
        self,
        task: Task,
        all_paths: dict[str, Any],
        domain_order: list[str],
    ) -> list[_Candidate]:
        """
        Deterministic candidate ranking for greedy:
        - same cheap prefilter as RL env: keep only nodes with path+memory if any exist
        - otherwise fall back to all nodes and let full constraints checking reject them
        - final validation is done separately through the same fast/cached checks as RL env
        """
        domain_rank = {domain_id: idx for idx, domain_id in enumerate(domain_order)}
        prefiltered = self._prefilter_candidate_nodes(task, domain_order, all_paths)
        use_prefilter = len(prefiltered) > 0
        candidates: list[_Candidate] = []

        for domain_id in domain_order:
            g = self._resource_manager.get_domain_graph(domain_id)
            for node_id in _iter_real_nodes(g):
                if use_prefilter and node_id not in prefiltered:
                    continue

                transfer_time, _ = _get_path_entry(all_paths, node_id)
                path_penalty = 0.0 if transfer_time is not None else 1e6
                score = self._score_node(g, node_id) + path_penalty
                candidates.append(_Candidate(domain_id=domain_id, node_id=node_id, score=score))

        candidates.sort(key=lambda c: (c.score, domain_rank[c.domain_id], str(c.node_id)))
        return candidates

    def _constraint_code(self, task: Task, constraints_details: dict) -> int:
        if constraints_details.get("placed"):
            return 0
        if task.splittable:
            return 4
        if constraints_details.get("memory_overload", 0) > 0:
            return 1
        if constraints_details.get("path_not_found", False):
            return 2
        if constraints_details.get("not_schedulable", False):
            if constraints_details.get("arrival_not_schedulable", False):
                return -3
            return 3
        return -1

    def _record_task_penalty(self, cur_time: int, task: Task, constraints_details: dict) -> float:
        penalty = 0.0
        if self._use_penalty:
            penalty = float(self._calculate_penalty(task, constraints_details))
            self._resource_manager.penalty_history.add_penalty(cur_time, penalty)
        self.penalties_unscaled.append(penalty)
        return penalty

    def _check_node_candidate_cached(self, task: Task, node: str, path: Any, cached: dict):
        rm = self._resource_manager
        graph = rm.get_global_graph()
        avail_bw = rm.calculate_available_bandwidth(path)

        max_memory = graph.nodes[node]['max_memory']
        memory_left = max_memory - (graph.nodes[node]['memory'] + task.memory)
        constraints_details = {
            "placed": False,
            "memory_overload": max(0, -memory_left),
            "memory_overload_ratio": max(0, -memory_left) / max_memory,
        }
        if memory_left < 0:
            rm.memory_fail += 1
            return False, constraints_details, 0.0, avail_bw, None

        constraints = cached.get("constraints") or {}
        constraints_details.update(constraints)
        arrival_time = cached.get("arrival_time")
        end_time = cached.get("end_time")

        if constraints.get("path_not_found"):
            rm.transfer_fail += 1
        elif constraints.get("arrival_not_schedulable"):
            rm.transfer_fail += 1
        elif constraints.get("not_schedulable"):
            rm.deadline_fail += 1

        constraints_met = (arrival_time is not None) and (end_time is not None)
        return constraints_met, constraints_details, 0.0, avail_bw, end_time

    def _check_node_candidate_constraints(
        self,
        task: Task,
        node_id: str,
        all_paths: dict[str, Any],
        schedule_cache: Optional[dict[str, Any]],
        schedule_cache_key: Any,
        bandwidth_fraction: float = 1.0,
        bandwidth_to_take: Optional[int] = None,
    ):
        transfer_time, path = _get_path_entry(all_paths, node_id)

        if (
            not getattr(task, "splittable", False)
            and bandwidth_fraction == 1.0
            and bandwidth_to_take is None
            and isinstance(schedule_cache, dict)
        ):
            task_key = self._resource_manager._make_task_cache_key(task)
            if task_key == schedule_cache_key:
                cached = schedule_cache.get(node_id)
                if cached is not None:
                    return self._check_node_candidate_cached(task, node_id, path, cached)

        return self._resource_manager._deploy_task_fast(
            task.start_time,
            task,
            node_id,
            path=path,
            bandwidth_fraction=bandwidth_fraction,
            bandwidth_to_take=bandwidth_to_take,
        )

    def _select_non_split_candidate(
        self,
        task: Task,
        ranked_candidates: list[_Candidate],
        all_paths: dict[str, Any],
        schedule_cache: Optional[dict[str, Any]],
        schedule_cache_key: Any,
    ) -> Optional[_Candidate]:
        if not ranked_candidates:
            return None

        candidate_to_deploy = ranked_candidates[0]
        for candidate in ranked_candidates:
            candidate_to_deploy = candidate
            try:
                constraints_met, _, _, _, _ = self._check_node_candidate_constraints(
                    task,
                    candidate.node_id,
                    all_paths,
                    schedule_cache,
                    schedule_cache_key,
                )
            except Exception:
                LOG.debug(
                    "Greedy: candidate validation failed for task %s -> node %s",
                    getattr(task, "task_id", None),
                    candidate.node_id,
                    exc_info=True,
                )
                continue
            if constraints_met:
                return candidate

        return candidate_to_deploy

    def _select_split_candidate_for_domain(
        self,
        task: Task,
        domain_id: str,
        all_paths: dict[str, Any],
        schedule_cache: Optional[dict[str, Any]],
        schedule_cache_key: Any,
    ) -> Optional[_SplitChoice]:
        ranked_candidates = self._rank_candidates(task, all_paths, [domain_id])
        if not ranked_candidates:
            return None

        required_frac = min(1.5 / max(len(self._domain_sequence()), 1), 1.0)
        task_alt = get_task_fraction(task, required_frac)
        task_alt.splittable = False

        fallback = ranked_candidates[0]
        for candidate in ranked_candidates:
            try:
                constraints_met, _, _, _, _ = self._check_node_candidate_constraints(
                    task_alt,
                    candidate.node_id,
                    all_paths,
                    schedule_cache,
                    schedule_cache_key,
                    bandwidth_fraction=required_frac,
                )
            except Exception:
                LOG.debug(
                    "Greedy: split candidate validation failed for task %s -> node %s",
                    getattr(task, "task_id", None),
                    candidate.node_id,
                    exc_info=True,
                )
                continue

            if not constraints_met:
                continue

            try:
                _, _, max_fraction, available_bandwidth, _ = self._check_node_candidate_constraints(
                    task,
                    candidate.node_id,
                    all_paths,
                    schedule_cache,
                    schedule_cache_key,
                )
            except Exception:
                LOG.debug(
                    "Greedy: split max-fraction check failed for task %s -> node %s",
                    getattr(task, "task_id", None),
                    candidate.node_id,
                    exc_info=True,
                )
                max_fraction = 0.0
                available_bandwidth = None

            return _SplitChoice(
                domain_id=candidate.domain_id,
                node_id=candidate.node_id,
                score=candidate.score,
                max_fraction=float(max_fraction or 0.0),
                available_bandwidth=available_bandwidth,
            )

        return _SplitChoice(
            domain_id=fallback.domain_id,
            node_id=fallback.node_id,
            score=fallback.score,
            max_fraction=0.0,
            available_bandwidth=None,
        )

    def _deploy_split_task(
        self,
        cur_time: int,
        task: Task,
        all_paths: dict[str, Any],
        schedule_cache: Optional[dict[str, Any]],
        schedule_cache_key: Any,
    ) -> tuple[dict, str]:
        rm = self._resource_manager
        domain_sequence = self._domain_sequence()
        split_choices: dict[str, _SplitChoice] = {}
        max_fractions: list[float] = []

        for domain_id in domain_sequence:
            choice = self._select_split_candidate_for_domain(
                task,
                domain_id,
                all_paths,
                schedule_cache,
                schedule_cache_key,
            )
            if choice is not None:
                split_choices[domain_id] = choice
                max_fractions.append(max(0.0, float(choice.max_fraction)))
            else:
                max_fractions.append(0.0)

        constraints_details = {"placed": False, "slices": {}}
        chosen_split: list[tuple[str, float]] = []

        if sum(max_fractions) <= 0.0:
            return constraints_details, ""

        fractions_raw = fit_task_fractions(max_fractions, max_fractions)
        if fractions_raw is None:
            return constraints_details, ""

        fractions = [float(frac) for frac in fractions_raw]
        cpu_parts = divide_int(task.cpu, fractions)
        size_parts = divide_int(task.size, fractions)

        all_slices_placed = True
        for domain_id, fraction, cpu_part, size_part in zip(domain_sequence, fractions, cpu_parts, size_parts):
            if cpu_part == 0:
                continue

            choice = split_choices.get(domain_id)
            if choice is None:
                all_slices_placed = False
                continue

            task_part = copy.deepcopy(task)
            task_part.cpu = cpu_part
            task_part.size = size_part

            _, path = _get_path_entry(all_paths, choice.node_id)
            available_bandwidth = choice.available_bandwidth
            if available_bandwidth is None:
                available_bandwidth = rm.calculate_available_bandwidth(path)

            if isinf(available_bandwidth):
                bw_to_take = float("inf")
            else:
                bw_to_take = floor(float(available_bandwidth) * fraction)

            slice_constraints_met, slice_constraints_details, _, _, _ = rm.deploy_task(
                cur_time,
                task_part,
                choice.node_id,
                path=path,
                bandwidth_to_take=bw_to_take,
                calculate_penalty=(self._use_penalty and self._penalty_verbose),
            )
            all_slices_placed = all_slices_placed and slice_constraints_met
            constraints_details["slices"][choice.node_id] = slice_constraints_details
            chosen_split.append((choice.node_id, fraction))

        constraints_details["placed"] = all_slices_placed
        chosen_split_str = " ".join(f"{node}:{round(frac, 6)}" for node, frac in chosen_split)
        return constraints_details, chosen_split_str

    def _compute_final_interval_end(self) -> int:
        """
        Same as plotter.py: last_finish / last_finish_or_spawn / otherwise last_deadline.
        """
        rm = self._resource_manager
        if self._phi_final_interval == "last_finish":
            return int(rm.get_last_event_time())
        if self._phi_final_interval == "last_finish_or_spawn":
            return int(max(rm.get_last_event_time(), rm.latest_task_spawn))
        return int(rm.latest_task_deadline)

    def _calculate_penalty(self, task: Task, constraints_details: dict) -> float:
        constr = constraints_details or {}

        if self._penalty_type == 'if_placed':
            penalty_not_placed = lambda: 0.2
            return (not constr.get('placed', False)) * penalty_not_placed()

        if self._penalty_type == 'constraints_verbose':
            penalty_memory_overload = lambda x: x * 0.3
            penalty_path_unavailable = lambda: 0.2
            penalty_deadline_miss = lambda x: x * 0.3
            penalty_cant_split = lambda: 0.4

            if constr.get('placed', False):
                return 0.0
            if not task.splittable:
                return (constr.get('memory_overload', 0) > 0) * penalty_memory_overload(
                    constr.get('memory_overload_ratio', 0.0)
                ) + constr.get('path_not_found', False) * penalty_path_unavailable() + constr.get(
                    'not_schedulable', False
                ) * penalty_deadline_miss(
                    float(constr.get('deadline_miss', 0.0)) / float(task.max_response)
                )
            return penalty_cant_split()

        if self._penalty_type == 'legacy':
            penalty_memory_overload = lambda x: x * 0.5
            penalty_path_unavailable = lambda: 0.2
            penalty_not_schedulable = lambda: 0.2
            penalty_cant_split = lambda: 0.2

            if constr.get('placed', False):
                return 0.0
            if not task.splittable:
                return (constr.get('memory_overload', 0) > 0) * penalty_memory_overload(
                    constr.get('memory_overload_ratio', 0.0)
                ) + constr.get('path_not_found', False) * penalty_path_unavailable() + constr.get(
                    'not_schedulable', False
                ) * penalty_not_schedulable()
            return penalty_cant_split()

        if self._penalty_type == 'constraints':
            penalty_memory_overload = lambda: 0.2
            penalty_path_unavailable = lambda: 0.2
            penalty_not_schedulable = lambda: 0.2
            penalty_cant_split = lambda: 0.4

            if constr.get('placed', False):
                return 0.0
            if not task.splittable:
                return (constr.get('memory_overload', 0) > 0) * penalty_memory_overload() + constr.get(
                    'path_not_found', False
                ) * penalty_path_unavailable() + constr.get('not_schedulable', False) * penalty_not_schedulable()
            return penalty_cant_split()

        if self._penalty_type == 'constraints_verbose_v2':
            penalty_not_placed = lambda: 0.2 / 2
            penalty_memory_overload = lambda x: x * 0.3 / 2
            penalty_path_unavailable = lambda: 0.2 / 2
            penalty_deadline_miss = lambda x: x * 0.3 / 2
            penalty_cant_split = lambda: 0.4 / 2

            if constr.get('placed', False):
                return 0.0
            if not task.splittable:
                return penalty_not_placed() + (constr.get('memory_overload', 0) > 0) * penalty_memory_overload(
                    constr.get('memory_overload_ratio', 0.0)
                ) + constr.get('path_not_found', False) * penalty_path_unavailable() + constr.get(
                    'not_schedulable', False
                ) * penalty_deadline_miss(
                    float(constr.get('deadline_miss', 0.0)) / float(task.max_response)
                )
            return penalty_not_placed() + penalty_cant_split()

        # Fallback to "if_placed" behavior
        penalty_not_placed = lambda: 0.2
        return (not constr.get('placed', False)) * penalty_not_placed()

    def step(self, topology: nx.MultiDiGraph, tasks: list[Task], iteration_num: int) -> nx.MultiDiGraph:
        # iteration directory (keep compatibility with the old artifact format)
        iteration_path = os.path.join(self._experiment_dir, f"iteration{iteration_num}")
        os.makedirs(iteration_path, exist_ok=True)

        # reset outputs
        self.placements = []
        self.chosen_node_history = []
        self.constraints_history = []
        self.penalties_unscaled = []
        self.phi_history = []
        self.final_phi = None
        self.episode_penalty = 0.0

        # Keep the same stable ordering as RL env.
        tasks_sorted = sorted(tasks, key=lambda t: int(t.start_time))

        rm = self._resource_manager

        for task in tasks_sorted:
            cur_time = int(task.start_time)

            rm.perform_events(cur_time)
            rm.update_time_bounds(task)

            if task == tasks_sorted[0]:
                g0 = self._resource_manager.get_domain_graph(self._resource_manager.get_domain_ids()[0])
                for n in list(g0.nodes)[:3]:
                    LOG.info("Greedy debug node=%s keys=%s", n, sorted(list(g0.nodes[n].keys()))[:50])

            # domains by current load
            domain_ids = list(rm.get_domain_ids())
            domain_ids.sort(key=lambda d: (self._domain_load(d), str(d)))

            try:
                all_paths = rm.calculate_all_transfer_times(task)
                rm.calculate_all_end_times(task, all_paths)
                schedule_cache = rm.get_schedule_cache(task)
                schedule_cache_key = rm._make_task_cache_key(task) if schedule_cache is not None else None
            except Exception:
                LOG.exception(
                    "Greedy: failed to prepare path/schedule cache for task %s",
                    getattr(task, "task_id", None),
                )
                all_paths = {}
                schedule_cache = None
                schedule_cache_key = None

            if task.splittable:
                constraints_details, chosen_repr = self._deploy_split_task(
                    cur_time,
                    task,
                    all_paths,
                    schedule_cache,
                    schedule_cache_key,
                )
                self.chosen_node_history.append(chosen_repr)
                self.constraints_history.append(self._constraint_code(task, constraints_details))
                self._record_task_penalty(cur_time, task, constraints_details)

                if not constraints_details.get("placed", False):
                    continue

                self.placements.append(chosen_repr)
            else:
                ranked_candidates = self._rank_candidates(task, all_paths, domain_ids)
                if not ranked_candidates:
                    LOG.error("Greedy: no candidate nodes found for task %s", getattr(task, "task_id", None))
                    constraints_details = {"placed": False}
                    self.chosen_node_history.append("")
                    self.constraints_history.append(self._constraint_code(task, constraints_details))
                    self._record_task_penalty(cur_time, task, constraints_details)
                    continue

                cand = self._select_non_split_candidate(
                    task,
                    ranked_candidates,
                    all_paths,
                    schedule_cache,
                    schedule_cache_key,
                )
                if cand is None:
                    constraints_details = {"placed": False}
                    self.chosen_node_history.append("")
                    self.constraints_history.append(self._constraint_code(task, constraints_details))
                    self._record_task_penalty(cur_time, task, constraints_details)
                    continue

                # exactly one placement attempt
                try:
                    _, path = _get_path_entry(all_paths, cand.node_id)
                    deploy_res = rm.deploy_task(
                        cur_time,
                        task,
                        task_dst=cand.node_id,
                        path=path,
                        calculate_penalty=(self._use_penalty and self._penalty_verbose),
                    )
                except TypeError:
                    deploy_res = rm.deploy_task(
                        cur_time,
                        task,
                        cand.node_id,
                        path,
                        (self._use_penalty and self._penalty_verbose),
                    )
                except Exception:
                    LOG.exception(
                        "Greedy: deploy_task crashed for task %s -> node %s",
                        getattr(task, "task_id", None),
                        cand.node_id,
                    )
                    continue

                placed_ok = None
                if isinstance(deploy_res, tuple) and deploy_res and isinstance(deploy_res[0], bool):
                    placed_ok = deploy_res[0]

                constraints_details = {}
                if isinstance(deploy_res, tuple) and len(deploy_res) > 1 and isinstance(deploy_res[1], dict):
                    constraints_details = deploy_res[1]
                else:
                    constraints_details = {"placed": bool(placed_ok)}

                self.chosen_node_history.append(cand.node_id)
                self.constraints_history.append(self._constraint_code(task, constraints_details))
                self._record_task_penalty(cur_time, task, constraints_details)

                if placed_ok is False:
                    LOG.warning(
                        "Greedy: deploy_task returned placed=False for task %s -> node %s",
                        getattr(task, "task_id", None),
                        cand.node_id,
                    )
                    continue

                self.placements.append(cand.node_id)

            # diagnostic phi history: compute using current last_time
            try:
                last_time_now = self._compute_final_interval_end()
                # Do not advance real RM state into the future in the middle of the loop:
                # otherwise we can end up "in the past" and get out-of-order history.
                virtual_hist, _ = rm.perform_events_virtually(last_time_now)
                phi_now = float(self._phi(virtual_hist, rm.penalty_history, 0, last_time_now))
                self.phi_history.append(phi_now)
            except Exception:
                # not critical - diagnostics only
                LOG.debug("Greedy: unable to append phi_history for task %s", getattr(task, "task_id", None), exc_info=True)

        # final metrics strictly as in plotter.py
        try:
            last_time = self._compute_final_interval_end()
            rm.perform_events(last_time + 1)
            self.episode_penalty = float(rm.penalty_history.penalty_sum(0, last_time))
            self.final_phi = float(self._phi(rm.resource_history, rm.penalty_history, 0, last_time))
            self.penalties_unscaled.append(self.episode_penalty)
        except Exception:
            LOG.exception("Greedy: failed to compute final metrics")
            self.final_phi = None
            self.episode_penalty = 0.0

        # compatibility with previous greedy_run artifacts
        try:
            placements_json = json.dumps([self.placements], ensure_ascii=False)
            with open(os.path.join(HistoryTracker._result_folder, "greedy_placements_0-0.json"), "w", encoding="utf-8") as f:
                f.write(placements_json)
        except Exception:
            LOG.debug("Greedy: failed to save greedy_placements_0-0.json", exc_info=True)

        try:
            phi_json = json.dumps([self.phi_history], ensure_ascii=False)
            with open(os.path.join(HistoryTracker._result_folder, "greedy_phi.json"), "w", encoding="utf-8") as f:
                f.write(phi_json)
        except Exception:
            LOG.debug("Greedy: failed to save greedy_phi.json", exc_info=True)

        try:
            chosen_nodes_json = json.dumps([self.chosen_node_history], ensure_ascii=False)
            with open(os.path.join(HistoryTracker._result_folder, "greedy_chosen_nodes.json"), "w", encoding="utf-8") as f:
                f.write(chosen_nodes_json)
        except Exception:
            LOG.debug("Greedy: failed to save greedy_chosen_nodes.json", exc_info=True)

        try:
            penalties_json = json.dumps([self.penalties_unscaled], ensure_ascii=False)
            with open(os.path.join(HistoryTracker._result_folder, "greedy_penalties_unscaled.json"), "w", encoding="utf-8") as f:
                f.write(penalties_json)
        except Exception:
            LOG.debug("Greedy: failed to save greedy_penalties_unscaled.json", exc_info=True)

        try:
            constraints_json = json.dumps([self.constraints_history], ensure_ascii=False)
            with open(os.path.join(HistoryTracker._result_folder, "greedy_constraints.json"), "w", encoding="utf-8") as f:
                f.write(constraints_json)
        except Exception:
            LOG.debug("Greedy: failed to save greedy_constraints.json", exc_info=True)

        return topology
