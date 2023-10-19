

class Graph(object):
    def __init__(self, current_topology):
        self.generate_graph(current_topology)

    def generate_graph(self, graph):
        self.n_nodes = graph.number_of_nodes()
        self.n_links = graph.number_of_edges()
        self.cpu_remained: dict[str, int] = {}
        self.memory_remained: dict[str, int] = {}
        self.in_free_links: dict[str, float] = {}  # number of free incoming links to a node
        self.out_free_links: dict[str, float] = {}  # number of free outcoming links from a node
        self.link_traffic = [0.0] * self.n_links

        self.node_labels: dict[int, str] = {}
        self.node_indices: dict[str, int] = {}
        idx = 0
        link_ids_dict = {}
        cur_node_idx = 0
        for i in graph.nodes:
            graph.nodes[i]['cpu'] = 0
            graph.nodes[i]['memory'] = 0
            graph.nodes[i]['usage'] = 0
            assert(graph.nodes[i].get('max_cpu') is not None)  # DEBUG
            assert(graph.nodes[i].get('max_memory') is not None)  # DEBUG
            self.node_labels[cur_node_idx] = cur_node_idx
            self.node_indices[i] = cur_node_idx
            cur_node_idx += 1

        for i, j, m in graph.edges:
            # graph[i][j][m]['label'] = graph[i][j][m]['id']
            graph[i][j][m]['id'] = idx
            graph[i][j][m]['link_traffic'] = 0.0
            graph[i][j][m]['free_bandwidth'] = graph[i][j][m]['bandwidth']
            graph[i][j][m]['current_tasks'] = []
            # G[i][j][m]['increments'] = 1
            # G[i][j][m]['reductions'] = 1
            # G[i][j][m]['weight'] = copy.deepcopy(self.init_weights[idx])
            link_ids_dict[idx] = (i, j, m)
            idx += 1
        self.G = graph
        incoming_nodes, outcoming_nodes = self._generate_node_adjacencies(graph)
        self.G.add_node('graph_data', link_ids_dict=link_ids_dict, incoming_nodes=incoming_nodes,
                        outcoming_nodes=outcoming_nodes)
        self.nodes = [i for i in graph.nodes if i != 'graph_data']
        self.n_nodes = len(self.nodes)

    def _generate_node_adjacencies(self, G):
        # assuming G doesn't have a 'graph_data' node yet
        incoming_nodes = []
        outcoming_nodes = []
        for i in G.nodes:
            for j in G.neighbors(i):
                incoming_nodes.append(self.node_indices[i])
                outcoming_nodes.append(self.node_indices[j])
        return incoming_nodes, outcoming_nodes

    def shortest_paths(self, start_node, target_node):
        all_paths = []
        explored = []

        queue = [[start_node]]

        while queue:
            path = queue.pop(0)
            node = path[-1]

            if node not in explored:
                for neighbour in self.G.neighbors(node):
                    new_path = list(path)
                    new_path.append(neighbour)
                    queue.append(new_path)

                    if neighbour == target_node:
                        if len(all_paths):
                            if len(all_paths[0]) > len(new_path):
                                all_paths = []
                                all_paths.append(new_path)
                            elif len(all_paths[0]) == len(new_path):
                                all_paths.append(new_path)
                        else:
                            all_paths.append(new_path)
                explored.append(node)

        return all_paths
