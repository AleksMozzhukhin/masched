import networkx as nx
import heapq as h
import time
from cfn_stand.paths.base import BasePathCalculator
from cfn_stand.data_structures import GraphPathElement

class MCPCalculator(BasePathCalculator):
    def calculate_transit_route(self,
                                domain_graph: nx.MultiDiGraph,
                                source: str, destination: str) -> list[GraphPathElement]:
        return self.calculate(domain_graph, None, None, source, destination)

    def _get_graph_path_data(self, topology, source, destination=None):
        width = {node: float("-inf") for node in topology}
        width[source] = float("inf")
        previous = {node: None for node in topology}
        pq = [(0, source)]
        current_bandwidth = nx.get_edge_attributes(topology, 'current_bandwidth')
        bandwidth = nx.get_edge_attributes(topology, 'bandwidth')
        capacity = {key[:2]: bandwidth[key] - current_bandwidth.get(key, 0) for key in bandwidth}

        while True:
            u = source
            if (u == destination) or (pq == []):
                break
            for node in list(topology.neighbors(u)):
                if (u, node) in capacity:
                    capacity_on_node = max(width[node], min(width[u], capacity[(u, node)]))
                else:
                    capacity_on_node = max(width[node], min(width[u], capacity[(node, u)]))
                if capacity_on_node > width[node]:
                    width[node] = capacity_on_node
                    previous[node] = u
                    h.heappush(pq, (-width[node], node))
            source = h.heappop(pq)[1]
        return width, previous

    def calculate(self,
                  topology: nx.MultiDiGraph,
                  transit_graph: nx.MultiDiGraph,
                  domain_graphs: dict[str, nx.MultiDiGraph],
                  source: str, destination: str) -> list[GraphPathElement]:
        """ Calculates path from source to destination with maximum minimum capacity of link.

            Parameters
            ----------
            topology : graph
              A NetworkX MultiDiGraph

            source : str
              Name of source node.

            destination : str
              Name of destination node.

            Returns
            -------
            path: list
              Maximum minimum capacity path,
              list with nodes, included in the path.
        """
        if transit_graph is not None and domain_graphs is not None:
            domains = nx.get_node_attributes(topology, 'domain_id')
            graph = nx.compose_all((domain_graphs[domains[source]], transit_graph, domain_graphs[domains[destination]]))
        else:
            graph = topology
        width, previous = self._get_graph_path_data(graph, source, destination)

        dest = destination
        path = list()
        while previous[dest] is not None:
            path.append(GraphPathElement(previous[dest], dest, 0, width[destination]))
            dest = previous[dest]

        path = path[::-1]

        return path

    def calculate_all(self,
                      topology: nx.MultiDiGraph,
                      transit_graph: nx.MultiDiGraph,
                      domain_graphs: dict[str, nx.MultiDiGraph],
                      source: str) -> dict[str, list[GraphPathElement]]:
        all_edge_paths = {}

        width, previous = self._get_graph_path_data(topology, source)

        for node in topology.nodes:
            dest = node
            path = list()
            while previous[dest] is not None:
                path.append(GraphPathElement(previous[dest], dest, 0, width[node]))
                dest = previous[dest]

            path = path[::-1]
            all_edge_paths[node] = path

        return all_edge_paths
