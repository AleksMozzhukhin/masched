import networkx
import networkx as nx
import os
import json
from cfn_stand.algorithm.base import BaseAlgorithm
from cfn_stand.data_structures import Task
from cfn_stand.resource_manager import ResourceManager
from typing import Callable, Optional
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.config import Config
from cfn_stand.history import HistoryTracker
from functools import partial
from itertools import cycle, islice

import logging

LOG = logging.getLogger(__name__)


class GreedyAlgorithm(BaseAlgorithm):
    def __init__(
        self,
        resource_manager: ResourceManager,
        phi_func: Callable,
        experiment_dir: str,
        model_dir: str,
    ):
        super().__init__(resource_manager, phi_func, experiment_dir, model_dir)
        conf = Config.config()
        if conf is None or conf.greedy is None:
            raise Exception("Passed conf is None")
        self._alpha = conf.greedy.alpha
        self._beta = conf.greedy.beta
        self._reward_time_diff = conf.mate.reward_time_diff
        self._penalty_scaling = conf.mate.penalty_scaling
        self.placements = []
        self.phi_history = []

    def _calculate_load(self, domain: str) -> float:
        # Calculate the load of the domain using the formula provided
        topology = self._resource_manager.get_domain_graph(domain)
        c_used = sum(topology.nodes[node]["cpu"] for node in topology.nodes)
        C = sum(topology.nodes[node]["max_cpu"] for node in topology.nodes)
        s_used = sum(topology.nodes[node]["memory"] for node in topology.nodes)
        S = sum(topology.nodes[node]["max_memory"] for node in topology.nodes)
        return self._alpha * (c_used / C) + self._beta * (s_used / S)

    def bfs_slice(self, task: Task, graph: networkx.MultiDiGraph, domain: str, depth: int):
        # for distance in range(networkx.diameter(graph) + 1):
        # for distance in range(int(networkx.diameter(graph) / 2) + 1):
        for distance in range(depth):
            nodes_at_distance = networkx.descendants_at_distance(graph, task.start_node, distance)
            # sorted_nodes = list(islice(cycle(nodes_at_distance), self._offsets[domain], self._offsets[domain] + len(graph)))
            # sorted_nodes = list(sorted(nodes_at_distance, key=lambda node: graph.nodes[node]["cpu"]))
            sorted_nodes = list(nodes_at_distance)
            for n in sorted_nodes:
                yield n

    def _place_task(
        self, task: Task, domain: str, deploy_task_call: Callable, paths
    ) -> Optional[str]:
        # Get the domain graph for the current domain
        domain_graph = self._resource_manager.get_domain_graph(domain)
        LOG.debug("current task cpu req is %d", task.cpu)

        # Sort the machines so that free machines are prioritized. They will be first because they have ["cpu"] of 0
        # free_machines = list(
        #     sorted(domain_graph.nodes, key=lambda node: domain_graph.nodes[node]["cpu"]))

        free_machines = list(islice(cycle(domain_graph), self._offsets[domain], self._offsets[domain] + len(domain_graph)))
        # free_machines = self.bfs_slice(task, domain_graph, domain, 2)

        # LOG.debug("%s", list(islice(free_machines, len(domain_graph))))

        # Try to place the task on each machine in the domain
        iter_offset = 0
        for machine in free_machines:
            if (
                deploy_task_call(
                    task_dst=machine, path=paths.get(machine, None), deploy=False
                )[0]
                and domain_graph.nodes[machine]["cpu"] == 0
            ):
                # If the machine has enough resources, log the placement
                LOG.debug(
                    "Task %s placed on machine %s in domain %s",
                    task.task_id,
                    machine,
                    domain,
                )
                self._offsets[domain] += iter_offset + 1
                return machine
            else:
                iter_offset += 1

        # free_machines = self.bfs_slice(task, domain_graph, domain, 7)
        iter_offset = 0
        for machine in free_machines:
            if (
                deploy_task_call(
                    task_dst=machine, path=paths.get(machine, None), deploy=False
                )[0]
            ):
                # If the machine has enough resources, log the placement
                LOG.debug(
                    "Task %s placed on machine %s in domain %s",
                    task.task_id,
                    machine,
                    domain,
                )
                self._offsets[domain] += iter_offset + 1
                return machine
            else:
                iter_offset += 1

        LOG.debug(
            "Failed to place task %s in domain %s; trying the next domain",
            task.task_id,
            domain,
        )
        LOG.debug("Current load of domain %s: %s", domain, self._calculate_load(domain))
        return None

    def step(
        self, topology: nx.MultiDiGraph, tasks: list[Task], iteration_num: int
    ) -> nx.MultiDiGraph:

        self._offsets = {
            dom : 0
            for dom in self._resource_manager.get_domain_ids()
        }

        iteration_path = os.path.join(self._experiment_dir, f"iteration{iteration_num}")
        if not os.path.exists(iteration_path):
            os.makedirs(iteration_path)

        global_graph = self._resource_manager.get_global_graph()
        transit_graph = self._resource_manager.get_transit_graph()
        domain_graphs = self._resource_manager._domain_graphs

        for task in tasks:
            task.splittable = False
            self._resource_manager.update_time_bounds(task)
            self._resource_manager.perform_events(task.start_time)

            # Calculate load for each domain
            domain_loads = {
                domain: self._calculate_load(domain)
                for domain in self._resource_manager.get_domain_ids()
            }
            LOG.debug(domain_loads)
            # Sort domains by load
            sorted_domains = sorted(domain_loads, key=domain_loads.get)

            paths = self._resource_manager._path_calculator.calculate_all(
                global_graph, transit_graph, domain_graphs, task.start_node
            )

            for domain in sorted_domains:
                # Try to place the task in the domain

                deploy_task_call = partial(
                    self._resource_manager.deploy_task,
                    task.start_time,
                    task,
                    calculate_penalty=False,
                )

                machine = self._place_task(task, domain, deploy_task_call, paths)

                if machine is not None:
                    self.placements.append(machine)
                    # If the task can be placed, deploy the task

                    deploy_task_call(task_dst=machine, path=paths.get(machine, None))

                    last_time = self._resource_manager.latest_task_deadline
                    # last_time = self._resource_manager.get_last_event_time()
                    # self._resource_manager.perform_events(last_time + 1)
                    res_hist_extrapol_post_placing, all_cur_tasks_end_new = \
                        self._resource_manager.perform_events_virtually(task.start_time)

                    self._resource_manager.penalty_history.add_penalty(task.start_time, 0.0)

                    phi_start_time = (
                            task.start_time - self._reward_time_diff
                            if task.start_time > self._reward_time_diff
                            else 0
                    )
                    phi = self._phi(
                        res_hist_extrapol_post_placing,
                        self._resource_manager.penalty_history,
                        # 0,
                        phi_start_time,
                        all_cur_tasks_end_new,
                    )
                    self.phi_history.append(phi)

                    break
            else:
                LOG.error("Failed to place task %s", task.task_id)
                self._resource_manager.penalty_history.add_penalty(task.start_time, 0.2 * self._penalty_scaling)

        PhiCalculator.end_episode()
        # PhiCalculator.plot_result()

        placements_json = json.dumps([self.placements])
        with open(os.path.join(HistoryTracker._result_folder, 'greedy_placements_0-0.json'), 'w') as f:
            f.write(placements_json)

        phi_json = json.dumps([self.phi_history])
        with open(os.path.join(HistoryTracker._result_folder, 'greedy_phi.json'), 'w') as f:
            f.write(phi_json)

        return topology
