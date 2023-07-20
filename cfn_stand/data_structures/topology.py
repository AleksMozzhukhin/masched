import networkx
from typing import Optional
from pydantic import BaseModel
import copy


class Topology:
    def __init__(self, path_to_graph: str):
        with open(path_to_graph, 'rb') as file_graph:
            self._initial_topology: networkx.MultiDiGraph = networkx.readwrite.read_gml(file_graph)
        self._check()

    def _check(self):
        for i in self._initial_topology.nodes:
            if self._initial_topology.nodes[i].get('cpu') is None:
                self._initial_topology.nodes[i]['cpu'] = 0.0
            if self._initial_topology.nodes[i].get('memory') is None:
                self._initial_topology.nodes[i]['memory'] = 0.0
            assert (self._initial_topology.nodes[i].get('max_cpu') is not None)  # DEBUG
            assert (self._initial_topology.nodes[i].get('max_memory') is not None)  # DEBUG
        for i, j, m in self._initial_topology.edges:
            if self._initial_topology[i][j][m].get('link_traffic') is None:
                self._initial_topology[i][j][m]['link_traffic'] = 0.0

    def get(self) -> networkx.MultiDiGraph:
        current_topology: networkx.MultiDiGraph = copy.deepcopy(self._initial_topology)
        return current_topology
