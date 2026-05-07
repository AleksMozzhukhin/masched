import networkx
import os
import copy
from cfn_stand.resource_manager import ResourceManager
from cfn_stand.data_structures import InputData, Tasks
from cfn_stand.algorithm.base import BaseAlgorithm
from cfn_stand.paths.base import BasePathCalculator
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.history import HistoryTracker
from cfn_stand.config import Config
from typing import Optional, Callable

import logging
LOG = logging.getLogger(__name__)


class ExperimentController:
    def __init__(self, path_to_inputs: str, episode_duration: int, num_iterations: int,
                 algorithm: BaseAlgorithm, path_calculator: BasePathCalculator,
                 phi_func: Callable, resource_manager: ResourceManager, experiment_dir: str,
                 phi_final_interval: str):
        self.input_data = InputData(path_to_inputs)
        self.path_to_inputs = path_to_inputs
        self.episode_duration = episode_duration
        self.num_iterations = num_iterations
        self.algorithm = algorithm
        self.path_calculator = path_calculator
        self.phi = phi_func
        self.resource_manager = resource_manager
        self.experiment_dir = experiment_dir
        self.phi_final_interval = phi_final_interval

        config = Config.config()
        if config.mate.reward == 'greedy_phi':
            self.algorithm.set_greedy_phi(self.input_data.greedy_phi)

    def _resolve_task_file(self, task_file: str) -> str:
        candidates = []
        if os.path.isabs(task_file):
            candidates.append(task_file)
        else:
            candidates.append(os.path.join(self.path_to_inputs, task_file))
            candidates.append(task_file)
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(f"Task file not found: {task_file}")

    def _load_task_suites(self, task_files: list[str]) -> list[dict]:
        suites = []
        for task_file in task_files:
            resolved_path = self._resolve_task_file(task_file)
            suites.append(
                {
                    "name": os.path.basename(task_file),
                    "path": resolved_path,
                    "tasks": Tasks(resolved_path).get_all(),
                }
            )
        return suites

    def _get_current_topology(self) -> networkx.MultiDiGraph:
        return self.input_data.topology.get()

    def _end_iteration(self):
        PhiCalculator.end_iteration()

    def run(self):
        topo = self.input_data.topology.get()
        self.resource_manager.initialize_topology(topo)
        PhiCalculator.init_from_config()
        PhiCalculator.init_input_data_values([t.start_time for t in self.input_data.tasks.get_all()], len(topo.nodes()))

        config = Config.config()
        train_task_files = getattr(config.mate, "train_task_files", []) or []
        if train_task_files and hasattr(self.algorithm, "set_training_task_suites"):
            self.algorithm.set_training_task_suites(self._load_task_suites(train_task_files))
        validation_task_files = getattr(config.mate, "validation_task_files", []) or []
        if validation_task_files and hasattr(self.algorithm, "set_validation_task_suites"):
            self.algorithm.set_validation_task_suites(self._load_task_suites(validation_task_files))

        for iteration in range(self.num_iterations):
            LOG.debug(f"ITERATION {iteration}:")
            iteration_path = os.path.join(self.experiment_dir, f'iteration{iteration}')
            os.makedirs(iteration_path, exist_ok=True)
            HistoryTracker.set_result_folder(iteration_path)
            PhiCalculator.set_plot_folder(iteration_path)

            current_topo = self.input_data.topology.get()
            self.algorithm.step(current_topo, self.input_data.tasks.get_all(), iteration)
            self._end_iteration()

        if self.phi_final_interval == 'last_finish':
            last_time = self.resource_manager.get_last_event_time()
        elif self.phi_final_interval == 'last_finish_or_spawn':
            last_time = max(self.resource_manager.get_last_event_time(), self.resource_manager.latest_task_spawn)
        elif self.phi_final_interval == 'last_deadline':
            last_time = self.resource_manager.latest_task_deadline
        self.resource_manager.perform_events(last_time + 1)
        penalty = self.resource_manager.penalty_history.penalty_sum(0, last_time)
        phi, phi_vector = self.phi(self.resource_manager.resource_history, self.resource_manager.penalty_history, 0, last_time, return_vector=True)
        LOG.info(f'Phi value for whole schedule: {phi} (cpu load = {phi_vector[0]:.4f}, '
                 f'mem load = {phi_vector[1]:.6f}, cpu dev = {phi_vector[2]:.6f}, '
                 f'mem dev = {phi_vector[3]:.4f}, penalty (unscaled) = {phi_vector[4]:.4f})')
        LOG.info(f'Penalty value for whole schedule: {penalty}')
        return phi, penalty
