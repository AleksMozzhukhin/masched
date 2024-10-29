import os
import json
from cfn_stand.data_structures.topology import Topology
from cfn_stand.data_structures.tasks import Tasks


class InputData:
    def __init__(self, path_to_folder):
        self._tasks = Tasks(os.path.join(path_to_folder, 'tasks.json'))
        self._topology = Topology(os.path.join(path_to_folder, 'topology.gml'))

        self._greedy_phi = None
        try:
            with open(os.path.join(path_to_folder, 'greedy_phi.json')) as f:
                greedy_phi_string = f.read()
            self._greedy_phi = json.loads(greedy_phi_string)[0]
            print('Parsed greedy phi values')
        except FileNotFoundError:
            pass

    @property
    def topology(self):
        return self._topology

    @property
    def tasks(self):
        return self._tasks

    @property
    def greedy_phi(self):
        print('Getting greedy phi values')
        return self._greedy_phi
