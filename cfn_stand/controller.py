import networkx
import os
import copy
from cfn_stand.resource_manager import ResourceManager
from cfn_stand.data_structures import InputData
from cfn_stand.algorithm.base import BaseAlgorithm
from cfn_stand.paths.base import BasePathCalculator
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.history import HistoryTracker
from typing import Optional, Callable

import logging
LOG = logging.getLogger(__name__)


class ExperimentController:
    def __init__(self, path_to_inputs: str, episode_duration: int, num_iterations: int,
                 algorithm: BaseAlgorithm, path_calculator: BasePathCalculator,
                 phi_func: Callable, resource_manager: ResourceManager, experiment_dir: str):
        self.input_data = InputData(path_to_inputs)
        self.episode_duration = episode_duration
        self.num_iterations = num_iterations
        self.algorithm = algorithm
        self.path_calculator = path_calculator
        self.phi = phi_func
        self.resource_manager = resource_manager
        self.experiment_dir = experiment_dir

    def _get_current_topology(self) -> networkx.MultiDiGraph:
        return self.input_data.topology.get()

    def _end_iteration(self):
        PhiCalculator.end_iteration_and_plot_graph()
        PhiCalculator.plot_full(all_iterations=False)

    def run(self):
        topo = self.input_data.topology.get()
        self.resource_manager.initialize_topology(topo)
        PhiCalculator.init(topo)

        for iteration in range(self.num_iterations):
            iteration_path = os.path.join(self.experiment_dir, f'iteration{iteration}')
            HistoryTracker.set_result_folder(iteration_path)
            PhiCalculator.set_plot_folder(iteration_path)

            current_topo = self.input_data.topology.get()
            self.algorithm.step(current_topo, self.input_data.tasks.get_all(), iteration)
            self._end_iteration()
            PhiCalculator.init(topo)
