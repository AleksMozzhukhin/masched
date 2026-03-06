from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Callable, Optional, Iterable, Tuple, Any

import networkx as nx

from cfn_stand.algorithm.base import BaseAlgorithm
from cfn_stand.config import Config
from cfn_stand.data_structures import Task
from cfn_stand.history import HistoryTracker
from cfn_stand.resource_manager import ResourceManager

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Candidate:
    domain_id: str
    node_id: str
    score: float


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
        self.phi_history: list[float] = []
        self.final_phi: Optional[float] = None
        self.episode_penalty: float = 0.0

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

    def _node_fit_quick(self, domain_graph: nx.MultiDiGraph, node_id: str, task: Task) -> bool:
        nd = domain_graph.nodes[node_id]

        # used
        cpu_used = _safe_float(nd.get("cpu", nd.get("cpu_used", nd.get("used_cpu", 0.0))))
        mem_used = _safe_float(nd.get("memory", nd.get("mem_used", nd.get("used_memory", 0.0))))

        # capacity (keys often differ)
        cpu_max = _safe_float(nd.get("max_cpu", nd.get("cpu_max", nd.get("cpu_capacity", nd.get("cpu_total", 0.0)))))
        mem_max = _safe_float(
            nd.get("max_memory", nd.get("mem_max", nd.get("mem_capacity", nd.get("memory_total", 0.0)))))

        # If capacity is unknown/zero, do NOT filter (otherwise you get "Placed: 0" forever)
        if cpu_max <= 0.0 or mem_max <= 0.0:
            return True

        # NOTE: cpu in the model is "work volume", not instantaneous load.
        # Therefore cpu_used + task.cpu > cpu_max is incorrect and can
        # discard fully feasible tasks. We only keep the coarse check:
        # if even at full node capacity the task cannot
        # fit into max_response, there is no point in trying.
        try:
            cpu_max_f = float(cpu_max)
            if cpu_max_f > 0 and float(task.cpu) > 0 and int(task.max_response) > 0:
                min_exec_time = float(task.cpu) / cpu_max_f
                if min_exec_time > float(task.max_response) + 1e-9:
                    return False
        except Exception:
            pass

        if mem_used + float(task.memory) > mem_max + 1e-9:
            return False
        return True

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

    def _choose_candidate(
        self,
        task: Task,
        paths: dict[str, Any],
        domain_order: list[str],
        use_quick_fit: bool = True,
    ) -> Optional[_Candidate]:
        """
        Candidate selection (domain, node) is deterministic:
        - domains ordered by ascending current load
        - within a domain, pick the node with minimal score among those
          with an available path and passing a quick cpu/mem fit.
        """
        best: Optional[_Candidate] = None

        for domain_id in domain_order:
            g = self._resource_manager.get_domain_graph(domain_id)

            candidates: list[_Candidate] = []
            for node_id in _iter_real_nodes(g):
                path = _get_path(paths, node_id)

                # if a path is truly missing, we can continue (deploy_task likely fails),
                # but do NOT skip only due to key type mismatch.
                # To keep greedy reasonable, strongly penalize missing paths.
                path_penalty = 0.0 if path is not None else 1e6

                if use_quick_fit and not self._node_fit_quick(g, node_id, task):
                    continue

                score = self._score_node(g, node_id) + path_penalty
                candidates.append(_Candidate(domain_id=domain_id, node_id=node_id, score=score))

            if not candidates:
                continue

            candidates.sort(key=lambda c: (c.score, str(c.node_id)))
            cand = candidates[0]

            if best is None or cand.score < best.score:
                best = cand

        return best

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
        self.phi_history = []
        self.final_phi = None
        self.episode_penalty = 0.0

        # keep task order fixed
        tasks_sorted = sorted(tasks, key=lambda t: (int(t.start_time), str(getattr(t, "task_id", ""))))

        rm = self._resource_manager
        global_graph = rm.get_global_graph()
        transit_graph = rm.get_transit_graph()
        domain_graphs = rm._domain_graphs  # used in the current greedy_run.py as well

        for task in tasks_sorted:
            cur_time = int(task.start_time)

            rm.update_time_bounds(task)
            rm.perform_events(cur_time)

            if task == tasks_sorted[0]:
                g0 = self._resource_manager.get_domain_graph(self._resource_manager.get_domain_ids()[0])
                for n in list(g0.nodes)[:3]:
                    LOG.info("Greedy debug node=%s keys=%s", n, sorted(list(g0.nodes[n].keys()))[:50])

            # domains by current load
            domain_ids = list(rm.get_domain_ids())
            domain_ids.sort(key=lambda d: (self._domain_load(d), str(d)))

            # paths from start_node (as in current greedy_run)
            try:
                start_node = task.start_node

                # normalize start_node type to global_graph node types
                # (most common cause of empty paths)
                if start_node not in global_graph.nodes:
                    # try str
                    sn_str = str(start_node)
                    if sn_str in global_graph.nodes:
                        start_node = sn_str
                    else:
                        # try int (if possible)
                        try:
                            sn_int = int(start_node)
                            if sn_int in global_graph.nodes:
                                start_node = sn_int
                        except Exception:
                            pass

                paths = rm._path_calculator.calculate_all(
                    global_graph, transit_graph, domain_graphs, start_node
                )


            except Exception:
                LOG.exception("Path calculation failed for task %s (start_node=%s)", getattr(task, "task_id", None), task.start_node)
                paths = {}

            cand = self._choose_candidate(task, paths, domain_ids, use_quick_fit=True)
            if cand is None:
                LOG.warning(
                    "Greedy: no feasible candidate by quick checks for task %s, retrying without prefilter",
                    getattr(task, "task_id", None),
                )
                cand = self._choose_candidate(task, paths, domain_ids, use_quick_fit=False)
                if cand is None:
                    LOG.error("Greedy: no fallback candidate found for task %s", getattr(task, "task_id", None))
                    if self._use_penalty:
                        # No deploy attempt was possible, so record the minimal "not placed" penalty explicitly.
                        penalty = float(self._calculate_penalty(task, {"placed": False}))
                        rm.penalty_history.add_penalty(cur_time, penalty)
                    continue

            # exactly one placement attempt
            try:
                # deploy_task in env is called with calculate_penalty=self.use_penalty :contentReference[oaicite:5]{index=5}
                deploy_res = rm.deploy_task(
                    cur_time,
                    task,
                    task_dst=cand.node_id,
                    path=paths.get(cand.node_id, None),
                    calculate_penalty=(self._use_penalty and self._penalty_verbose),
                )
            except TypeError:
                # in case of a signature without task_dst/path keywords (keep max compatibility)
                deploy_res = rm.deploy_task(
                    cur_time,
                    task,
                    cand.node_id,
                    paths.get(cand.node_id, None),
                    (self._use_penalty and self._penalty_verbose),
                )
            except Exception:
                LOG.exception("Greedy: deploy_task crashed for task %s -> node %s", getattr(task, "task_id", None), cand.node_id)
                continue

            # Try to detect whether placement succeeded (keep compatibility across versions)
            placed_ok = None
            if isinstance(deploy_res, tuple) and deploy_res:
                # often the first element is bool placed
                if isinstance(deploy_res[0], bool):
                    placed_ok = deploy_res[0]

            # Penalties must be computed the same as in env; otherwise metrics are not comparable.
            if self._use_penalty and isinstance(deploy_res, tuple) and len(deploy_res) > 1:
                constraints_details = deploy_res[1] if isinstance(deploy_res[1], dict) else {}
                penalty = float(self._calculate_penalty(task, constraints_details))
                rm.penalty_history.add_penalty(cur_time, penalty)
            if placed_ok is False:
                LOG.warning("Greedy: deploy_task returned placed=False for task %s -> node %s", getattr(task, "task_id", None), cand.node_id)
                continue

            # treat as placed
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

        return topology
