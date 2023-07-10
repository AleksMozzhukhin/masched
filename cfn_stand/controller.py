import networkx
import os
import copy
from cfn_stand.data_structures import InputData
from cfn_stand.algorithm.base import BaseAlgorithm
from cfn_stand.paths.base import BasePathCalculator
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.history import HistoryTracker
from typing import Optional, Callable

import logging
LOG = logging.getLogger(__name__)


class ExperimentController:
    def __init__(self, path_to_inputs: str, lsdb_period: int, episode_duration: int, num_iterations: int,
                 algorithm: BaseAlgorithm, path_calculator: BasePathCalculator,
                 phi_func: Callable, experiment_dir: str):
        self.input_data = InputData(path_to_inputs)
        self.period = lsdb_period
        self.episode_duration = episode_duration
        self.num_iterations = num_iterations
        self.algorithm = algorithm
        self.path_calculator = path_calculator
        self.phi = phi_func
        self.experiment_dir = experiment_dir

    def _get_current_topology_and_time(self, current_time: int) -> tuple[networkx.MultiDiGraph, int]:
        # get topology and time when topology last changed
        current_topology, change_time = self.input_data.topology.get(current_time + self.period)

        # if topology changed between (current_time, current_time+period),
        # then current time is actually the time when it changed,
        # because our algorithm was run because of the change, not because a period has passed
        if (change_time is not None) and (current_time < change_time < current_time + self.period):
            return current_topology, change_time

        # otherwise, no changes to topology in the experiment yet, or the change was too long ago
        return current_topology, current_time + self.period

    def _end_iteration(self):
        PhiCalculator.end_iteration_and_plot_graph()
        PhiCalculator.plot_full(all_iterations=False)

    def run(self) -> float:
        current_time = 0
        # topology doesn't change in current implementation, TODO
        topo, _ = self._get_current_topology_and_time(-self.period)
        topo_init = topo.copy()

        # initial state of nodes and links, for being able to calculate phi before any algorithm steps
        for i in topo_init.nodes:
            if topo_init.nodes[i].get('cpu') is None:
                topo_init.nodes[i]['cpu'] = 0.0
            if topo_init.nodes[i].get('memory') is None:
                topo_init.nodes[i]['memory'] = 0.0
            assert (topo_init.nodes[i].get('max_cpu') is not None)  # DEBUG
            assert (topo_init.nodes[i].get('max_memory') is not None)  # DEBUG
        for i, j, m in topo_init.edges:
            if topo_init[i][j][m].get('link_traffic') is None:
                topo_init[i][j][m]['link_traffic'] = 0.0

        result_topo = topo_init.copy()
        PhiCalculator.init(topo_init)

        for iteration in range(self.num_iterations):
            iteration_path = os.path.join(self.experiment_dir, f'iteration{iteration}')
            HistoryTracker.set_result_folder(iteration_path)
            PhiCalculator.set_plot_folder(iteration_path)

            current_topo = topo_init.copy() # not implemented topology changing yet

            # TODO this phi calculation doesn't consider previous states of topology, so no time averaging applied
            phi = self.phi(result_topo, current_time)

            current_tasks = self.input_data.tasks.get(current_time, current_time + self.episode_duration)
            if not current_tasks:
                # yet assuming there will be no tasks anymore, TODO if needed different behavior
                # looping the input data
                current_time = 0
                current_tasks = self.input_data.tasks.get(current_time, current_time + self.episode_duration)
                PhiCalculator.init(topo_init, current_time)

            LOG.info(f'current time: {current_time}')
            LOG.info(f'Iteration: {iteration}, phi: {phi:.6f}')

            print(f"TASKS at t={current_time}") # DEBUG
            for task in current_tasks:
                print(task) # DEBUG
            print() # DEBUG

            result_topo = self.algorithm.step(current_topo, current_time, current_tasks, iteration)
            if iteration == self.num_iterations - 1:
                phi = self.phi(result_topo, current_time + self.episode_duration)
            self._end_iteration()
            PhiCalculator.init(topo_init, current_time + self.episode_duration)
            current_time += self.episode_duration
        LOG.info(f'phi after experiment: {phi:.6f}')
        return phi
