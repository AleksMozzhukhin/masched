import networkx
import os
from typing import Optional, Callable
from cfn_stand.resource_manager import ResourceManager
from cfn_stand.algorithm.base import BaseAlgorithm
from cfn_stand.data_structures import Task
from cfn_stand.algorithm.mate.lib.run_experiment import Runner

import logging
LOG = logging.getLogger(__name__)


class MateAlgorithm(BaseAlgorithm):
    def __init__(self, resource_manager: ResourceManager, phi_func: Callable, experiment_dir: str, model_dir: str):
        super().__init__(resource_manager, phi_func, experiment_dir, model_dir)
        self._runner: Optional[Runner] = None

    def step(self, topology: networkx.MultiDiGraph, tasks: list[Task], iteration_num: int) -> networkx.MultiDiGraph:
        if not self._runner:
            self._runner = Runner(
                    topology, self._resource_manager, self._phi,
                    checkpoint_dir=os.path.join(self._experiment_dir, f'iteration{iteration_num}', 'model'),
                    save_checkpoints=True, reload_model=bool(self._model_dir), model_dir=self._model_dir
            )
        self._runner.update(tasks, os.path.join(self._experiment_dir, f'iteration{iteration_num}', 'model'))
        if self._greedy_phi:
            self._runner.set_greedy_phi(self._greedy_phi)

        self._runner.run_experiment()
        return self._resource_manager.get_global_graph()
