import copy
import networkx
import bisect
from typing import Any
from math import ceil
from collections import defaultdict
from cfn_stand.paths.base import BasePathCalculator
from cfn_stand.data_structures.tasks import Task
from cfn_stand.data_structures.paths import GraphPathElement


class Event:
    def __init__(self, t: int, event_type: str, data: dict[str, Any]):
        self.t = t
        self.event_type = event_type
        self.data = copy.deepcopy(data)


class Events:
    """
    Event manager.
    """
    def __init__(self):
        self.events: list[Event] = []
        self._timestamps: list[int] = []  # needed due to bisect.insort not having "key" argument before Python 3.10

    def add(self, event: Event) -> None:
        pos = bisect.bisect(self._timestamps, event.t)
        self._timestamps.insert(pos, event.t)
        self.events.insert(pos, event)

    def pop(self, idx=0) -> Event:
        # TODO, if only pop(0) is going to be used, then change the lists to deques
        event = self.events.pop(idx)
        self._timestamps.pop(idx)
        return event


DEFAULT_EDGE_ATTRIBUTES = {
    'link_traffic': 0.0,
}

DEFAULT_NODE_ATTRIBUTES = {
    # 'increments': 1,
    # 'reductions': 1,
    # 'weight': 0.0,
    'current_cpu': 0.0,
    'current_memory': 0.0,
}

FORBIDDEN_DOMAIN_NAMES = ['hyper', 'transit', 'global']


class ResourceManager:
    def __init__(self, path_calculator: BasePathCalculator):
        self._path_calculator = path_calculator
        self._initialized = False
        self._initial_graph = None
        self._global_graph = None
        self._transit_graph = networkx.MultiDiGraph()
        self._hyper_graph = networkx.MultiDiGraph()
        self._domain_graphs: dict[str, networkx.MultiDiGraph] = {}
        # The order for node lookup must be fixed for RL methods to work properly
        # these objects are for saving the order
        self._global_node_sequence = None
        self._transit_node_sequence = None
        self._hyper_node_sequence = None
        self._domain_node_sequences = {}

        self._events = Events()

    @property
    def number_of_domains(self):
        return len(self._domain_graphs)

    @property
    def global_node_sequence(self):
        return self._global_node_sequence

    @property
    def hyper_node_sequence(self):
        return self._hyper_node_sequence

    @property
    def transit_node_sequence(self):
        return self._transit_node_sequence

    def domain_node_sequence(self, domain_id):
        return self._domain_node_sequences[domain_id]

    def get_domain_ids(self):
        return list(self._domain_graphs.keys())

    def get_number_of_nodes(self, domain_id):
        return self._domain_graphs[domain_id].number_of_nodes()

    def get_domain_graph(self, domain_id):
        return self._domain_graphs[domain_id]

    def get_hyper_graph(self):
        self._calculate_hyper_graph_resources()
        return self._hyper_graph

    def get_hyper_node_domain_id(self, node):
        return self._hyper_graph.nodes[node]['domain_id']

    def get_transit_graph(self):
        self._calculate_transit_graph_traffic()
        return self._transit_graph

    def get_global_graph(self):
        return self._global_graph

    def _add_node_reference(self, domain_id, node):
        try:
            ref_list = self._global_graph.nodes[node]['references']
        except KeyError:
            self._global_graph.nodes[node]['references'] = [(domain_id, node)]
        else:
            ref_list.append((domain_id, node))

    def _add_edge_reference(self, graph_type, start, end, index, ref_start=None, ref_end=None, ref_index=None):
        ref_start = ref_start or start
        ref_end = ref_end or end
        ref_index = ref_index or index
        try:
            ref_list = self._global_graph.edges[start, end, index]['references']
        except KeyError:
            self._global_graph.edges[start, end, index]['references'] = [(graph_type, ref_start, ref_end, ref_index)]
        else:
            ref_list.append((graph_type, ref_start, ref_end, ref_index))

    def _create_transit_graph_routes(self):
        for start, start_data in self._transit_graph.nodes(data=True):
            for end, end_data in self._transit_graph.nodes(data=True):
                if start == end:
                    continue

                start_domain = start_data['domain_id']
                end_domain = end_data['domain_id']
                if start_domain != end_domain:
                    continue
                domain_graph = self._domain_graphs[start_domain]

                edge_path = self._path_calculator.calculate_transit_route(domain_graph, start, end)
                if not edge_path:
                    continue

                # minimum bandwidth on the path
                min_bw = None
                for elem in edge_path:
                    bw = domain_graph.edges[elem.from_, elem.to_, elem.index]['link_traffic']
                    if min_bw is None or bw < min_bw:
                        min_bw = bw

                try:
                    edge_data = self._transit_graph.edges[start, end, 0]
                except KeyError:
                    self._transit_graph.add_edge(start, end, key=0, link_traffic=min_bw, reference=edge_path)
                else:
                    edge_data['link_traffic'] = min_bw
                    edge_data['reference'] = edge_path

    def initialize_topology(self, topology: networkx.MultiDiGraph) -> None:
        self._initial_graph = copy.deepcopy(topology)
        self._global_graph = copy.deepcopy(self._initial_graph)

        added_domains = set()
        for node, node_data in self._global_graph.nodes(data=True):
            domain_id = node_data['domain_id']
            if domain_id in FORBIDDEN_DOMAIN_NAMES:
                raise Exception(f'Domain name cannot be any of the {FORBIDDEN_DOMAIN_NAMES}, these names are reserved')
            # process domain graph
            if domain_id not in self._domain_graphs:
                self._domain_graphs[domain_id] = networkx.MultiDiGraph()
            domain_graph = self._domain_graphs[domain_id]
            domain_graph.add_node(node, **node_data)
            self._add_node_reference(domain_id, node)

            # process hyper graph
            if domain_id not in added_domains:
                self._hyper_graph.add_node(domain_id, **node_data)
                added_domains.add(domain_id)

        for start, end, index, edge_data in self._global_graph.edges(keys=True, data=True):
            start_data = self._global_graph.nodes[start]
            end_data = self._global_graph.nodes[end]
            start_domain = start_data['domain_id']
            end_domain = end_data['domain_id']

            if start_domain == end_domain:
                # process only domain graph
                domain_graph = self._domain_graphs[start_domain]
                domain_graph.add_edge(start, end, key=index, **edge_data)
                self._add_edge_reference(start_domain, start, end, index)
                continue

            # process hyper graph
            self._hyper_graph.add_edge(start_domain, end_domain, key=index, **edge_data)
            self._add_edge_reference('hyper', start, end, index, ref_start=start_domain, ref_end=end_domain)

            # process transit graph
            self._transit_graph.add_node(start, **start_data)
            self._transit_graph.add_node(end, **end_data)
            self._transit_graph.add_edge(start, end, key=index, **edge_data)
            self._add_edge_reference('transit', start, end, index)

        self._calculate_hyper_graph_resources()
        self._create_transit_graph_routes()

        self._global_node_sequence = list(self._global_graph.nodes)
        self._transit_node_sequence = list(self._transit_graph.nodes)
        self._hyper_node_sequence = list(self._hyper_graph.nodes)
        for domain_id, domain in self._domain_graphs.items():
            self._domain_node_sequences[domain_id] = list(domain.nodes)

        self._initialized = True

    def reset_graph_attributes(self, edge_attributes=None, node_attributes=None):
        if edge_attributes is None:
            edge_attributes = list(DEFAULT_EDGE_ATTRIBUTES.keys())
        if type(edge_attributes) != list:
            edge_attributes = [edge_attributes]
        if node_attributes is None:
            node_attributes = list(DEFAULT_NODE_ATTRIBUTES.keys())
        if type(node_attributes) != list:
            node_attributes = [node_attributes]
        for i in self._global_node_sequence:
            for attribute in node_attributes:
                self._global_graph.nodes[i][attribute] = copy.deepcopy(DEFAULT_NODE_ATTRIBUTES[attribute])
        for i, j, m in self._global_graph.edges(keys=True):
            for attribute in edge_attributes:
                self._global_graph[i][j][m][attribute] = copy.deepcopy(DEFAULT_EDGE_ATTRIBUTES[attribute])

    def _calculate_transit_graph_traffic(self):
        """
        Look through all edges of the transit graph to find edges with "reference" parameter.
        The only edges with it are domain transit links, where reference is their path in global graph
        The traffic on these links must be updated from global graph as minimum bandwidth on the path

        Inter-domain links always have up-to-date information about their traffic
        """
        for start, end, edge_data in self._transit_graph.edges(data=True):
            try:
                reference = edge_data['reference']
            except KeyError:
                continue

            min_bw = None
            for elem in reference:
                bw = self._global_graph.edges[elem.from_, elem.to_, elem.index]['link_traffic']
                if min_bw is None or bw < min_bw:
                    min_bw = bw

            edge_data['link_traffic'] = min_bw

    def get_global_link_traffic(self):
        return self._get_link_traffic('global')

    def get_transit_link_traffic(self):
        self._calculate_transit_graph_traffic()
        return self._get_link_traffic('transit')

    def get_hyper_link_traffic(self):
        return self._get_link_traffic('hyper')

    def get_domain_link_traffic(self, domain_id: str):
        return self._get_link_traffic(domain_id)

    def _get_link_traffic(self, graph_type: str):
        if graph_type == 'global':
            edges = self._global_graph.edges(keys=True, data=True)
            nodes = self._global_node_sequence
        elif graph_type == 'hyper':
            edges = self._hyper_graph.edges(keys=True, data=True)
            nodes = self._hyper_node_sequence
        elif graph_type == 'transit':
            edges = self._transit_graph.edges(keys=True, data=True)
            nodes = self._transit_node_sequence
        else:
            # treat graph_type as domain_id
            edges = self._domain_graphs[graph_type].edges(keys=True, data=True)
            nodes = self._domain_node_sequences[graph_type]
        # nodes_in_total_traffic = defaultdict(float)
        # nodes_n_in_links = defaultdict(int)
        # nodes_out_total_traffic = defaultdict(float)
        # nodes_n_out_links = defaultdict(int)
        nodes_in_free_links = defaultdict(float)
        nodes_out_free_links = defaultdict(float)
        for i, j, m, edge_data in edges:
            traffic = edge_data['link_traffic']
            nodes_in_free_links[j] += (traffic < 1.0)
            nodes_out_free_links[i] += (traffic < 1.0)
        #     nodes_in_total_traffic[j] += traffic
        #     nodes_n_in_links[j] += 1
        #     nodes_out_total_traffic[i] += traffic
        #     nodes_n_out_links[i] += 1

        in_free_links = {}
        out_free_links = {}
        for i in nodes:
            in_free_links[i] = nodes_in_free_links.get(i) or 0.0
            out_free_links[i] = nodes_out_free_links.get(i) or 0.0
        #     if nodes_n_in_links.get(i) is not None:
        #         self.in_mean_traffic[i] = nodes_in_total_traffic[i] / nodes_n_in_links[i]
        #     else:
        #         self.in_mean_traffic[i] = 0.0
        #     if nodes_n_out_links.get(i) is not None:
        #         self.out_mean_traffic[i] = nodes_out_total_traffic[i] / nodes_n_out_links[i]
        #     else:
        #         self.out_mean_traffic[i] = 0.0
        return in_free_links, out_free_links

    def _calculate_hyper_graph_resources(self):
        """
        Calculate cpu and memory for every node of the hyper graph

        TODO Current implementation is bad: it is just a sum of resources for all domain nodes
            should probably be a vector but it is unknown how this vector can be used in ppo agent
        """
        for domain_id, node_data in self._hyper_graph.nodes(data=True):
            max_cpu_sum = 0
            max_memory_sum = 0
            cpu_sum = 0
            memory_sum = 0
            for d_node, d_node_data in self._domain_graphs[domain_id].nodes(data=True):
                max_cpu_sum += d_node_data['max_cpu']
                max_memory_sum += d_node_data['max_memory']
                cpu_sum += d_node_data['cpu']
                memory_sum += d_node_data['memory']

            node_data['max_cpu'] = max_cpu_sum
            node_data['max_memory'] = max_memory_sum
            node_data['cpu'] = cpu_sum
            node_data['memory'] = memory_sum

    def get_global_node_resources(self):
        return self._get_node_resources('global')

    def get_hyper_node_resources(self):
        return self._get_node_resources('hyper')

    def get_domain_node_resources(self, domain_id: str):
        return self._get_node_resources(domain_id)

    def _get_node_resources(self, graph_type: str):
        if graph_type == 'global':
            graph = self._global_graph
            nodes = self._global_node_sequence
        elif graph_type == 'hyper':
            graph = self._hyper_graph
            nodes = self._hyper_node_sequence
        elif graph_type == 'transit':
            graph = self._transit_graph
            nodes = self._transit_node_sequence
        else:
            # treat graph_type as domain_id
            graph = self._domain_graphs[graph_type]
            nodes = self._domain_node_sequences[graph_type]

        cpu_remained = {}
        memory_remained = {}
        for i in nodes:
            # TODO add node data into node sequence for better performance
            cpu_remained[i] = graph.nodes[i]['max_cpu'] - graph.nodes[i]['cpu']
            memory_remained[i] = graph.nodes[i]['max_memory'] - graph.nodes[i]['memory']
        return cpu_remained, memory_remained

    def deploy_task(self, cur_time, task: Task, task_dst: str, step_back=False) -> float:
        penalty_deadline_miss = lambda x: x / 10000.0 # TODO better and/or configurable
        penalty_node_overload = lambda x, y: (x + y) / 100.0 # TODO better and/or configurable
        penalty_links_overload = lambda: 1.0
        # TODO implement step_back=True behavior if needed
        print(f"DEPLOYING task at t={task.start_time} (deadline={task.max_response}, "
              f"rsrc {task.min_cpu} {task.min_memory}, size={task.size}, "
              f"duration={task.duration}) from SRC {task.start_node} to DST {task_dst}") # DEBUG
        penalty = 0.
        start_node: str = task.start_node
        end_time = task.start_time
        cpu_left = (
                self._global_graph.nodes[task_dst]['max_cpu'] -
                (self._global_graph.nodes[task_dst]['cpu'] + task.min_cpu)
        )
        memory_left = (
                    self._global_graph.nodes[task_dst]['max_memory'] -
                    (self._global_graph.nodes[task_dst]['memory'] + task.min_memory)
        )
        drop_task = False
        if cpu_left < 0 or memory_left < 0:
            drop_task = True
            # can't execute task on task_dst
            print(f"CONSTRAINTS: can't execute task on {task_dst}, overload by rsrc {-cpu_left}, "
                  f"{-memory_left}, penalty += "
                  f"{penalty_node_overload(max(-cpu_left, 0), max(-memory_left, 0))}") # DEBUG
            penalty += penalty_node_overload(max(-cpu_left, 0), max(-memory_left, 0))
        if start_node != task_dst:
            # reserving links to transfer task to task_dst
            path_edges = self.find_path(start_node, task_dst)
            if path_edges:
                print(f"found path = {path_edges}") # DEBUG
                for elem in path_edges:
                    end_time += ceil(task.size / self._global_graph[elem.from_][elem.to_][elem.index]['bandwidth'])
                    if not drop_task:
                        self.reserve_link(elem, end_time)
                        print(f"reserve link {elem} until {end_time}") # DEBUG
            else:
                drop_task = True
                print(f"CONSTRAINTS: path not found, penalty += {penalty_links_overload()}")
                penalty += penalty_links_overload()
        end_time += task.duration
        time_left = task.start_time + task.max_response - end_time
        if time_left < 0:
            # deadline missed. not dropping the task though
            print(f"CONSTRAINTS: deadline missed on {-time_left}, penalty += {penalty_deadline_miss(-time_left)}") # DEBUG
            penalty += penalty_deadline_miss(-time_left)
        if not drop_task:
            # reserving node resources for task execution
            print(f"reserve node {task_dst} resources: "
                  f"({self._global_graph.nodes[task_dst]['cpu']} + {task.min_cpu}) / {self._global_graph.nodes[task_dst]['max_cpu']}, "
                  f"({self._global_graph.nodes[task_dst]['memory']} + {task.min_memory}) / {self._global_graph.nodes[task_dst]['max_memory']} "
                  f"until {end_time}")  # DEBUG
            self.reserve_node_resources(task_dst, task.min_cpu, task.min_memory, end_time)
        print(f"total penalty = {penalty}") # DEBUG
        return penalty

    def find_path(self, source, destination) -> list[GraphPathElement]:
        return self._path_calculator.calculate(
                self.get_global_graph(), self.get_transit_graph(), self._domain_graphs,
                source, destination
        )

    def perform_events(self, current_time) -> None:
        while len(self._events.events) > 0 and self._events.events[0].t <= current_time:
            event = self._events.events[0]
            if event.event_type == 'free_node_resource':
                self.free_node_resources(event.data['node'], event.data['cpu'], event.data['memory'])
                print(f"free_node_resources({event.data['node']}, {event.data['cpu']}, {event.data['memory']})") # DEBUG
            elif event.event_type == 'free_link':
                self.free_link(event.data['link'])
                print(f"free link {event.data['link']}") # DEBUG
            self._events.pop(0)
            for node, node_data in self._global_graph.nodes(data=True):
                print(f"\tnode {node}:, rsrc {node_data.get('cpu')}, {node_data.get('memory')}") # DEBUG
            for i, j, m, edge_data in self._global_graph.edges(data=True, keys=True):
                print(f"\tlink {(i, j, m)}: {edge_data['link_traffic']}") # DEBUG

    def _reserve_link_reference(self, link: GraphPathElement) -> None:
        references = self._global_graph.edges[link.from_, link.to_, link.index].get('references', [])
        for graph_type, start, end, index in references:
            if graph_type == 'hyper':
                graph = self._hyper_graph
            elif graph_type == 'transit':
                graph = self._transit_graph
            else:
                graph = self._domain_graphs[graph_type]

            graph.edges[start, end, index]['link_traffic'] = 1.0

    def reserve_link(self, link: GraphPathElement, end_time: int) -> None:
        if self._global_graph.edges[link.from_, link.to_, link.index]['link_traffic'] == 1.0:
            print(f"link {link}: reserving already reserved link") # DEBUG
        self._global_graph.edges[link.from_, link.to_, link.index]['link_traffic'] = 1.0
        self._reserve_link_reference(link)
        self._events.add(Event(end_time, 'free_link', {'link': link}))

    def _free_link_reference(self, link: GraphPathElement) -> None:
        references = self._global_graph.edges[link.from_, link.to_, link.index].get('references', [])
        for graph_type, start, end, index in references:
            if graph_type == 'hyper':
                graph = self._hyper_graph
            elif graph_type == 'transit':
                graph = self._transit_graph
            else:
                graph = self._domain_graphs[graph_type]

            graph.edges[start, end, index]['link_traffic'] = 0.0

    def free_link(self, link: GraphPathElement) -> None:
        if self._global_graph.edges[link.from_, link.to_, link.index]['link_traffic'] == 0.0:
            print(f"link {link}: freeing already free link") # DEBUG
        self._global_graph.edges[link.from_, link.to_, link.index]['link_traffic'] = 0.0
        self._free_link_reference(link)

    def _reserve_node_reference(self, node: str, cpu: int, memory: int) -> None:
        references = self._global_graph.nodes[node].get('references', [])
        for domain_id, node in references:
            d_node_data = self._domain_graphs[domain_id].nodes[node]
            d_node_data['cpu'] += cpu
            d_node_data['memory'] += memory

            hyper_node_data = self._hyper_graph.nodes[domain_id]
            hyper_node_data['cpu'] += cpu
            hyper_node_data['memory'] += memory

    def reserve_node_resources(self, node: str, cpu: int, memory: int, end_time: int) -> None:
        self._global_graph.nodes[node]['cpu'] += cpu
        self._global_graph.nodes[node]['memory'] += memory
        self._reserve_node_reference(node, cpu, memory)
        if self._global_graph.nodes[node]['cpu'] > self._global_graph.nodes[node]['max_cpu']:
            assert False, f"node {node}: max cpu violation" # DEBUG
        if self._global_graph.nodes[node]['memory'] > self._global_graph.nodes[node]['max_memory']:
            assert False, f"node {node}: max memory violation" # DEBUG
        self._events.add(Event(end_time, 'free_node_resource', {'node': node, 'cpu': cpu, 'memory': memory}))

    def _free_node_reference(self, node: str, cpu: int, memory: int) -> None:
        references = self._global_graph.nodes[node].get('references', [])
        for domain_id, node in references:
            d_node_data = self._domain_graphs[domain_id].nodes[node]
            d_node_data['cpu'] -= cpu
            d_node_data['memory'] -= memory

            hyper_node_data = self._hyper_graph.nodes[domain_id]
            hyper_node_data['cpu'] -= cpu
            hyper_node_data['memory'] -= memory

    def free_node_resources(self, node: str, cpu: int, memory: int) -> None:
        self._global_graph.nodes[node]['cpu'] -= cpu
        self._global_graph.nodes[node]['memory'] -= memory
        self._free_node_reference(node, cpu, memory)
        if self._global_graph.nodes[node]['cpu'] < 0:
            print(f"node {node}: cpu free error") # DEBUG
        if self._global_graph.nodes[node]['memory'] < 0:
            print(f"node {node}: memory free error") # DEBUG
