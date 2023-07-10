import networkx
from cfn_stand.algorithm.base import BaseAlgorithm
from cfn_stand.data_structures import Task

import logging
LOG = logging.getLogger(__name__)


class DummyAlgorithm(BaseAlgorithm):
    def step(self, topology: networkx.MultiDiGraph, cur_time: int, tasks: list[Task], iteration_num: int) -> networkx.MultiDiGraph:
        LOG.debug('Running dummy algorithm')
        G = topology.copy()
        for i in G.nodes:
            G[i]['cpu'] = 0.0
            G[i]['memory'] = 0.0
            assert (G[i].get('max_cpu') is not None) # DEBUG
            assert (G[i].get('max_memory') is not None) # DEBUG
        for i, j, m in G.edges:
            G[i][j][m]['link_traffic'] = 0.0
        return G

