import os
from cfn_stand.data_structures.topology import Topology
from cfn_stand.data_structures.tasks import Tasks


class InputData:
    def __init__(self, path_to_folder):
        self._tasks = Tasks(os.path.join(path_to_folder, 'tasks.json'))
        self._topology = Topology(os.path.join(path_to_folder, 'topology.gml'),
                                  os.path.join(path_to_folder, 'topology_changes.json'))

    @property
    def topology(self):
        return self._topology

    @property
    def tasks(self):
        return self._tasks
