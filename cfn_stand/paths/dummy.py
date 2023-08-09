import networkx
import itertools
from networkx.algorithms import shortest_path
from cfn_stand.paths.base import BasePathCalculator
from cfn_stand.data_structures import GraphPathElement


class DummyPathCalculator(BasePathCalculator):
    def calculate_transit_route(self,
                                domain_graph: networkx.MultiDiGraph,
                                source: str, destination: str) -> list[GraphPathElement]:
        return self.calculate(domain_graph, None, None, source, destination)

    def _get_path_metric(self, topology: networkx.MultiDiGraph):
        inf_num = 1e15
        # link_traffic == 0.0 => path_metric = 1.0
        # link_traffic == 1.0 => path_metric = inf_num
        for i, j, m, edge_data in topology.edges(keys=True, data=True):
            topology[i][j][m]['path_metric'] = 1 / (1 - edge_data['link_traffic'] * (1 - 1 / inf_num))

    def calculate(self,
                  topology: networkx.MultiDiGraph,
                  transit_graph: networkx.MultiDiGraph,
                  domain_graphs: dict[str, networkx.MultiDiGraph],
                  source: str, destination: str) -> list[GraphPathElement]:
        try:
            path = shortest_path(topology, source, destination)
        except networkx.NetworkXNoPath:
            return []

        # pairwise is not in itertools until python 3.10
        def pairwise(iterable):
            # pairwise('ABCDEFG') --> AB BC CD DE EF FG
            a, b = itertools.tee(iterable)
            next(b, None)
            return zip(a, b)

        edge_path = []
        self._get_path_metric(topology)
        for node1, node2 in pairwise(path):
            edges = list(topology[node1][node2].keys())
            index = min(edges, key=lambda m: topology[node1][node2][m]['path_metric'])
            edge_path.append(GraphPathElement(node1, node2, index))

        return edge_path
