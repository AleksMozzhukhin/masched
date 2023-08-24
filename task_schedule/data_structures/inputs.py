import os
from data_structures.topology import Topology


class InputData:
    def __init__(self, path_to_folder):
        self._topology = Topology(os.path.join(path_to_folder, 'topology.gml'))

    @property
    def topology(self):
        return self._topology

