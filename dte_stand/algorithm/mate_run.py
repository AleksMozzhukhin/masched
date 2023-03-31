import networkx
import os
from dte_stand.algorithm.base import BaseAlgorithm
from dte_stand.data_structures import HashWeights, Flow
from dte_stand.algorithm.mate.lib.run_experiment import Runner

import logging
LOG = logging.getLogger(__name__)


class MateAlgorithm(BaseAlgorithm):
    def step(self, topology: networkx.MultiDiGraph, flows: list[Flow], iteration_num: int) -> HashWeights:
        if iteration_num > 0:
            model_dir = os.path.join(self._experiment_dir, f'iteration{iteration_num - 1}', 'model')
            reload_model = True
        else:
            model_dir = None
            reload_model = False
        return (
                Runner(topology, self._hash_function, self._phi,
                       checkpoint_dir=os.path.join(self._experiment_dir, f'iteration{iteration_num}', 'model'),
                       save_checkpoints=True, reload_model=reload_model, model_dir=model_dir)
                .run_experiment(topology, flows)
        )

