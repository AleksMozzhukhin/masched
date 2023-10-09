import networkx
import itertools
from networkx.algorithms import shortest_path
from cfn_stand.paths.base import BasePathCalculator
from cfn_stand.data_structures import GraphPathElement


# pairwise is not in itertools until python 3.10
def pairwise(iterable):
    # pairwise('ABCDEFG') --> AB BC CD DE EF FG
    a, b = itertools.tee(iterable)
    next(b, None)
    return zip(a, b)


class DummyPathCalculator(BasePathCalculator):
    def __init__(self):
        self._inf_num = 1e15

    def calculate_transit_route(self,
                                domain_graph: networkx.MultiDiGraph,
                                source: str, destination: str) -> list[GraphPathElement]:
        return self.calculate(domain_graph, None, None, source, destination)

    def _get_path_metric(self, topology: networkx.MultiDiGraph):
        for i, j, m, edge_data in topology.edges(keys=True, data=True):
            link_traffic = edge_data['current_bandwidth'] / float(edge_data['bandwidth'])
            topology[i][j][m]['path_metric'] = self._inf_num if link_traffic == 1. else 1. / (1. - link_traffic + 1e-3)

    def calculate(self,
                  topology: networkx.MultiDiGraph,
                  transit_graph: networkx.MultiDiGraph,
                  domain_graphs: dict[str, networkx.MultiDiGraph],
                  source: str, destination: str) -> list[GraphPathElement]:
        try:
            path = shortest_path(topology, source, destination)
        except networkx.NetworkXNoPath:
            return []

        edge_path = []
        self._get_path_metric(topology)
        available_path_bandwidth = None
        for node1, node2 in pairwise(path):
            edges = list(topology[node1][node2].keys())
            index_min = min(edges, key=lambda m: topology[node1][node2][m]['path_metric'])
            if index_min >= self._inf_num / 10.:
                # found path has infinite weight, which counts as path not found
                print("found path has infinite weight, so finite weight path is not found") # DEBUG
                return []
            edge_available_bandwidth = (
                    topology.edges[node1, node2, index_min]['bandwidth'] -
                    topology.edges[node1, node2, index_min]['current_bandwidth']
            )
            if available_path_bandwidth is None or edge_available_bandwidth < available_path_bandwidth:
                available_path_bandwidth = edge_available_bandwidth
            edge_path.append(GraphPathElement(node1, node2, index_min, capacity=available_path_bandwidth))

        return edge_path

    def calculate_all(self,
                      topology: networkx.MultiDiGraph,
                      transit_graph: networkx.MultiDiGraph,
                      domain_graphs: dict[str, networkx.MultiDiGraph],
                      source: str) -> dict[str, list[GraphPathElement]]:
        try:
            paths = shortest_path(topology, source)
        except networkx.NetworkXNoPath:
            return {}

        self._get_path_metric(topology)

        all_edge_paths = {}
        for destination, path in paths.items():
            edge_path = []
            available_path_bandwidth = None
            for node1, node2 in pairwise(path):
                edges = list(topology[node1][node2].keys())
                index_min = min(edges, key=lambda m: topology[node1][node2][m]['path_metric'])
                if index_min >= self._inf_num / 10.:
                    # found path has infinite weight, which counts as path not found
                    print("found path has infinite weight, so finite weight path is not found")  # DEBUG
                    edge_path = None
                    break
                edge_available_bandwidth = (
                            topology.edges[node1, node2, index_min]['bandwidth'] -
                            topology.edges[node1, node2, index_min]['current_bandwidth']
                )
                if available_path_bandwidth is None or edge_available_bandwidth < available_path_bandwidth:
                    available_path_bandwidth = edge_available_bandwidth
                edge_path.append(GraphPathElement(node1, node2, index_min, capacity=available_path_bandwidth))
            all_edge_paths[destination] = edge_path

        return all_edge_paths
