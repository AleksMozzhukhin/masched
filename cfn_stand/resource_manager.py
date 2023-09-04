import copy
import networkx
import bisect
from typing import Any, Optional
from math import ceil
from collections import defaultdict
from cfn_stand.paths.base import BasePathCalculator
from cfn_stand.data_structures.tasks import Task
from cfn_stand.data_structures.paths import GraphPathElement
from cfn_stand.resource_history import ResourceHistory
from cfn_stand.edf_scheduler import make_schedule
from logging import getLogger

INF_NUM = 1e15

LOG = getLogger(__name__)


class TaskExecution(object):
    """
    Calculates how many ticks of a task on a node were executed at any moment inside particular time interval.
    This time interval is
    FROM the moment the task was paused last time (or arrived on node, if wasn't paused yet)
    TO any moment in future ASSUMING it won't be paused more.
    If it's paused once more since the interval start, then the object data needs to be updated by pause_task method,
    after which calculation of ticks count will be correct for timestamps since the new pause time.
    So the object contains only the following data:
    continue_time timestamp and the number of cpu ticks remaining to execute at continue_time
    (and arrival_time timestamp, not used for calculation of remained cpu ticks).
    """
    def __init__(self, task: Task, node_cpu: float, arrival_time: int,
                 continue_time: Optional[int] = None, cpu_remained: Optional[int] = None):
        self.task = task
        self.node_cpu_ms = node_cpu / 1e3
        self.arrival_time = arrival_time
        self.continue_time = continue_time

        # how many cpu ticks remaining at continue_time
        self.cpu_remained = cpu_remained if cpu_remained is not None else task.cpu

        # calculated as if the task won't pause since continue_time.
        # if it will, then end_time is recalculated after each pause.
        if continue_time is None:
            self.end_time = None
        else:
            self.end_time = self.continue_time + ceil(self.cpu_remained / self.node_cpu_ms)

    def cpu_remained_at(self, t: int) -> int:
        """
        Returns how many cpu ticks will be remained at time t (assuming no pauses occur since continue_time)
        """
        if self.continue_time is None or t <= self.continue_time:
            return self.cpu_remained
        elif t >= self.end_time:
            return 0
        else:
            return ceil((t - self.continue_time) * self.node_cpu_ms) # node_cpu is in ticks/ms

    def pause_task(self, pause_time: int, continue_time: Optional[int] = None):
        """
        Update task data considering the task will pause at time_pause and continue at time_continue.
        """
        self.cpu_remained = self.cpu_remained_at(pause_time)
        self.continue_time = continue_time
        if self.continue_time is None:
            self.end_time = None
        else:
            self.end_time = self.continue_time + ceil(self.cpu_remained / self.node_cpu_ms)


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
    'current_bandwidth': 0.0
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
        self._transit_edge_sequence = None
        self._hyper_node_sequence = None
        self._domain_sequence = None
        self._domain_node_sequences = {}

        self._events = Events()
        self.tasks_exec: defaultdict[str, dict[str, TaskExecution]] = defaultdict(dict)

        # ResourceHistory class object, initialized in initialize_topology
        self._res_hist: Optional[ResourceHistory] = None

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

    @property
    def transit_edge_sequence(self):
        return self._transit_edge_sequence

    @property
    def resource_history(self):
        return self._res_hist

    @property
    def domain_sequence(self):
        return self._domain_sequence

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
                    bw = domain_graph.edges[elem.from_, elem.to_, elem.index]['current_bandwidth']
                    if min_bw is None or bw < min_bw:
                        min_bw = bw

                try:
                    edge_data = self._transit_graph.edges[start, end, 0]
                except KeyError:
                    self._transit_graph.add_edge(start, end, key=0, link_traffic=min_bw, reference=edge_path)
                else:
                    edge_data['current_bandwidth'] = min_bw
                    edge_data['reference'] = edge_path

    def initialize_topology(self, topology: networkx.MultiDiGraph) -> None:
        self._initial_graph = copy.deepcopy(topology)
        self._global_graph = copy.deepcopy(self._initial_graph)
        self._global_node_sequence = list(self._global_graph.nodes)
        self.reset_graph_attributes()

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

        self._transit_node_sequence = list(self._transit_graph.nodes)
        self._transit_edge_sequence = list(self._transit_graph.edges(keys=True, data=True))
        self._hyper_node_sequence = list(self._hyper_graph.nodes)
        for domain_id, domain in self._domain_graphs.items():
            self._domain_node_sequences[domain_id] = list(domain.nodes)
        self._domain_sequence = list(self._domain_graphs.keys())

        self._res_hist = ResourceHistory(self.get_global_graph())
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

        self._events = Events()
        self.tasks_exec = defaultdict(dict)
        self._res_hist = ResourceHistory(self.get_global_graph())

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
                bw = self._global_graph.edges[elem.from_, elem.to_, elem.index]['current_bandwidth']
                if min_bw is None or bw < min_bw:
                    min_bw = bw

            edge_data['current_bandwidth'] = min_bw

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
            traffic = edge_data['current_bandwidth']
            nodes_in_free_links[j] += traffic
            nodes_out_free_links[i] += traffic
        #     nodes_in_total_traffic[j] += traffic
        #     nodes_n_in_links[j] += 1
        #     nodes_out_total_traffic[i] += traffic
        #     nodes_n_out_links[i] += 1

        in_free_links = {}
        out_free_links = {}
        for i in nodes:
            in_free_links[i] = nodes_in_free_links.get(i, 0.0)
            out_free_links[i] = nodes_out_free_links.get(i, 0.0)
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

    def get_node_earliest_deadline(self, node):
        try:
            return min((task_exec.task.max_response for task_exec in self.tasks_exec[node].values()))
        except ValueError:
            # node schedule is empty
            return 1e8  # TODO something related to experiment

    def prepare_scheduler_input(self,
                                schedule_start_time: int,
                                task_remainders: list[TaskExecution]) -> list[tuple[str, int, int, int]]:
        """
        task_remainders: task execution data for all tasks that were assigned to considered node (excluding some finished tasks)
        Task data is up-to-date for t = schedule_start_time (unless the time is specified in field description, like cpu_remained)
        Returns all remainders of tasks from task_remainders by moment schedule_start_time in format
        list[(task_id, arrival_timestamp, execution_duration, deadline_timestamp)]
        """
        tasks_data = []
        tasks_exec_time_remained = defaultdict(int)
        for task_execution in task_remainders:
            task = task_execution.task
            cpu_remained = task_execution.cpu_remained_at(schedule_start_time)
            execution_duration = ceil(cpu_remained / task_execution.node_cpu_ms)
            deadline_time = task.start_time + task.max_response
            tasks_data.append((task.task_id, task_execution.arrival_time, execution_duration, deadline_time))
        return tasks_data

    def deploy_task(self, cur_time, task: Task, task_dst: str, step_back=False, virtual=False, path=None) -> float:
        penalty_deadline_miss = lambda x: x / 10000.0 # TODO better and/or configurable
        penalty_non_schedulable = lambda: 2.0
        penalty_node_memory_overload = lambda x: x / 100.0
        penalty_links_overload = lambda: 1.0
        # TODO implement step_back=True behavior if needed
        LOG.debug(f"{'DEPLOYING' if not virtual else 'CHECKING'} task {task.task_id} at t={task.start_time} (deadline={task.max_response}, "
                  f"rsrc {task.cpu} {task.memory}, size={task.size}, "
                  f"from SRC {task.start_node} to DST {task_dst}")
        penalty = 0.
        start_node: str = task.start_node
        transfer_end_time = cur_time
        memory_left = (
                    self._global_graph.nodes[task_dst]['max_memory'] -
                    (self._global_graph.nodes[task_dst]['memory'] + task.memory)
        )
        drop_task = False
        if memory_left < 0:
            drop_task = True
            # can't execute task on task_dst
            LOG.debug(f"CONSTRAINTS: can't execute task on {task_dst}, overload by memory {-memory_left}, "
                      f"penalty += "
                      f"{penalty_node_memory_overload(max(-memory_left, 0))}")
            penalty += penalty_node_memory_overload(max(-memory_left, 0))

        if start_node != task_dst:
            # reserving links to transfer task to task_dst
            if not path:
                path = self.find_path(start_node, task_dst)
            transfer_time, common_bandwidth = self.calculate_transfer_time(task, path)
            if transfer_time is not None:
                transfer_end_time += transfer_time
                LOG.debug(f"found path = {path}")
                for elem in path:
                    if not virtual and not drop_task:
                        self.reserve_link_bandwidth(elem, common_bandwidth, transfer_end_time)
                        LOG.debug(f"reserve link {elem} by bw {common_bandwidth} until {transfer_end_time}") # DEBUG
            else:
                drop_task = True
                LOG.debug(f"CONSTRAINTS: path not found, penalty += {penalty_links_overload()}")
                penalty += penalty_links_overload()

        node_tasks = self.tasks_exec[task_dst]
        node_tasks_extended = dict(node_tasks)
        node_tasks_extended[task.task_id] = TaskExecution(task, self._global_graph.nodes[task_dst]['max_cpu'],
                                                          arrival_time=transfer_end_time)
        tasks_data = self.prepare_scheduler_input(cur_time, list(node_tasks_extended.values()))
        tasks_schedule, schedulable = make_schedule(cur_time, tasks_data)
        # print("node_tasks_extended list:", node_tasks_extended.keys()) # DEBUG
        # print("node tasks_data:", tasks_data) # DEBUG
        # for k, v in node_tasks_extended.items():
        #     print(f"task {k} state:") # DEBUG
        #     print(v.arrival_time, v.continue_time, v.node_cpu_ms, v.cpu_remained_at(cur_time)) # DEBUG
        for k, v in tasks_schedule.items():
            LOG.debug(f"task {k} schedule: {v}")
        LOG.debug("schedulable:", schedulable)

        end_time = tasks_schedule[task.task_id][-1][-1]
        time_left = task.start_time + task.max_response - end_time
        if not schedulable:
            # deadline missed if we schedule this task
            drop_task = True
            LOG.debug(f"CONSTRAINTS: deadlines missed, penalty += {penalty_non_schedulable()}")
            penalty += penalty_non_schedulable()
        if not virtual and drop_task:
            # reserving node resources for task execution
            LOG.debug(f"reserve node {task_dst} resources: "
                      f"({self._global_graph.nodes[task_dst]['cpu']} + {task.cpu}) / "
                      f"{self._global_graph.nodes[task_dst]['max_cpu']}, "
                      f"({self._global_graph.nodes[task_dst]['memory']} + {task.memory}) / "
                      f"{self._global_graph.nodes[task_dst]['max_memory']} "
                      f"until {end_time}")
            self.remove_node_schedule(task_dst, cur_time)
            self._events.add(Event(cur_time, 'clear_node_resource', {'node': task_dst}))
            self.update_task_exec_states(task_dst, cur_time, node_tasks_extended)
            self.schedule_node_resources(task_dst, node_tasks_extended, tasks_schedule)
        LOG.debug(f"total penalty = {penalty}")
        return penalty

    # """
    # remove completed tasks' execution states from node
    # """
    # def clean_task_exec_states(self, node: str, cur_time: int):
    #     node_tasks_exec = self.tasks_exec[node]
    #     keys_to_remove = [task_id for task_id, task_exec in node_tasks_exec.items()
    #                       if task_exec.end_time is not None and task_exec.end_time <= cur_time]
    #     for task_id in keys_to_remove:
    #         node_tasks_exec.pop(task_id)

    def update_task_exec_states(self, node: str, cur_time: int,
                                task_exec_states_extended: dict[str, TaskExecution]):
        node_tasks_exec = self.tasks_exec[node]
        for task_id, task_exec in task_exec_states_extended.items():
            if task_id not in node_tasks_exec:
                node_tasks_exec[task_id] = task_exec
            else:
                task_exec = node_tasks_exec[task_id]
            task_exec.pause_task(cur_time)

    # def update_task_exec_states(self, node: str, cur_time: int,
    #                             task_exec_states_extended: dict[str, TaskExecution],
    #                             tasks_schedule: dict[str, list[tuple[int, int]]]):
    #     node_tasks_exec = self.tasks_exec[node]
    #     for task_id, task_exec in task_exec_states_extended.items():
    #         if task_id not in node_tasks_exec:
    #             node_tasks_exec[task_id] = task_exec
    #         else:
    #             task_exec = node_tasks_exec[task_id]
    #         task_schedule = tasks_schedule[task_id]
    #         continue_time, _ = task_schedule[0]
    #         assert(continue_time >= cur_time)
    #         assert(continue_time >= task_exec.arrival_time)
    #         task_exec.pause_task(cur_time, continue_time)

    def find_path(self, source, destination) -> list[GraphPathElement]:
        return self._path_calculator.calculate(
                self.get_global_graph(), self.get_transit_graph(), self._domain_graphs,
                source, destination
        )

    def calculate_transfer_time(self, task: Task, path: list[GraphPathElement]) -> tuple[Optional[int], int]:
        if path is None:
            return None, 0
        if not path:
            return 0, 0
        common_bandwidth = min(
            [self._global_graph[elem.from_][elem.to_][elem.index]['bandwidth'] -
             self._global_graph[elem.from_][elem.to_][elem.index]['current_bandwidth']
             for elem in path])
        if common_bandwidth > 0:
            transfer_time = ceil(task.size / common_bandwidth)
        else:
            transfer_time = None
        return transfer_time, common_bandwidth

    def calculate_all_transfer_times(self, task: Task) -> dict[str, tuple[int, list[GraphPathElement]]]:
        all_paths = self._path_calculator.calculate_all(
                self.get_global_graph(), self.get_transit_graph(), self._domain_graphs,
                task.start_node
        )
        for destination, path in all_paths.items():
            transfer_time, _ = self.calculate_transfer_time(task, path)
            # noinspection PyTypeChecker
            all_paths[destination] = (transfer_time, path)

        # noinspection PyTypeChecker
        return all_paths

    def perform_events(self, current_time) -> None:
        while len(self._events.events) > 0 and self._events.events[0].t <= current_time:
            event = self._events.events[0]
            if event.event_type == 'free_node_resource':
                self.free_node_resources(event.t, event.data['node'], event.data['cpu'], event.data['memory'])
                LOG.debug(f"free_node_resources({event.data['node']}, {event.data['cpu']}, {event.data['memory']})")
            elif event.event_type == 'reserve_node_resource':
                self.reserve_node_resources(event.t, event.data['node'], event.data['cpu'], event.data['memory'])
                LOG.debug(f"reserve_node_resources({event.data['node']}, {event.data['cpu']}, {event.data['memory']})")
            elif event.event_type == 'clear_node_resource':
                node = event.data['node']
                self.free_node_resources(
                        event.t, node, self._global_graph.nodes[node]['cpu'], self._global_graph.nodes[node]['memory'])
            elif event.event_type == 'free_link':
                self.free_link_bandwidth(event.data['link'], event.data['bandwidth'])
                LOG.debug(f"free link {event.data['link']}")
            elif event.event_type == 'resume_task':
                self.tasks_exec[event.data['node']][event.data['task_id']].pause_task(event.t, event.t)
                LOG.debug(f"resume task {event.data['node']} -> {event.data['task_id']}")
            elif event.event_type == 'pause_task':
                self.tasks_exec[event.data['node']][event.data['task_id']].pause_task(event.t)
                LOG.debug(f"pause task {event.data['node']} -> {event.data['task_id']}")
            elif event.event_type == 'finish_task':
                LOG.debug(f"finish task {event.data['node']} -> {event.data['task_id']}, cpu_remained = "
                          f"{self.tasks_exec[event.data['node']][event.data['task_id']].cpu_remained_at(event.t)}")
                self.tasks_exec[event.data['node']].pop(event.data['task_id'])
            self._events.pop(0)
            # for node, node_data in self._global_graph.nodes(data=True):
            #     print(f"\tnode {node}:, rsrc {node_data.get('cpu')}, {node_data.get('memory')}") # DEBUG
            # for i, j, m, edge_data in self._global_graph.edges(data=True, keys=True):
            #     print(f"\tlink {(i, j, m)}: {edge_data['current_bandwidth']}") # DEBUG

    def _reserve_link_reference(self, link: GraphPathElement, bandwidth: int) -> None:
        references = self._global_graph.edges[link.from_, link.to_, link.index].get('references', [])
        for graph_type, start, end, index in references:
            if graph_type == 'hyper':
                graph = self._hyper_graph
            elif graph_type == 'transit':
                graph = self._transit_graph
            else:
                graph = self._domain_graphs[graph_type]

            graph.edges[start, end, index]['current_bandwidth'] += bandwidth

    def reserve_link_bandwidth(self, link: GraphPathElement, bandwidth: int, end_time: int) -> None:
        link_data = self._global_graph.edges[link.from_, link.to_, link.index]
        if link_data['current_bandwidth'] + bandwidth > link_data['bandwidth']:
            LOG.debug(f"link {link}: reserving too much bandwidth")
        link_data['current_bandwidth'] += bandwidth
        self._reserve_link_reference(link, bandwidth)
        self._events.add(Event(end_time, 'free_link', {'link': link, 'bandwidth': bandwidth}))

    def _free_link_reference(self, link: GraphPathElement, bandwidth: int) -> None:
        references = self._global_graph.edges[link.from_, link.to_, link.index].get('references', [])
        for graph_type, start, end, index in references:
            if graph_type == 'hyper':
                graph = self._hyper_graph
            elif graph_type == 'transit':
                graph = self._transit_graph
            else:
                graph = self._domain_graphs[graph_type]

            graph.edges[start, end, index]['current_bandwidth'] -= bandwidth

    def free_link_bandwidth(self, link: GraphPathElement, bandwidth: int) -> None:
        link_data = self._global_graph.edges[link.from_, link.to_, link.index]
        if link_data['current_bandwidth'] - bandwidth < 0.0:
            LOG.debug(f"link {link}: freeing too much bandwidth")
        link_data['current_bandwidth'] -= bandwidth
        self._free_link_reference(link, bandwidth)

    def _reserve_node_reference(self, node: str, cpu: int, memory: int) -> None:
        references = self._global_graph.nodes[node].get('references', [])
        for domain_id, node in references:
            d_node_data = self._domain_graphs[domain_id].nodes[node]
            d_node_data['cpu'] += cpu
            d_node_data['memory'] += memory

            hyper_node_data = self._hyper_graph.nodes[domain_id]
            hyper_node_data['cpu'] += cpu
            hyper_node_data['memory'] += memory

    def reserve_node_resources(self, cur_time: int, node: str, cpu: int, memory: int) -> None:
        self._global_graph.nodes[node]['cpu'] += cpu
        self._global_graph.nodes[node]['memory'] += memory
        self._reserve_node_reference(node, cpu, memory)
        LOG.debug(f"update history at t={cur_time}")
        self._res_hist.update_history(node, cur_time, {'cpu': cpu, 'memory': memory})

        assert(self._global_graph.nodes[node]['cpu'] <= self._global_graph.nodes[node]['max_cpu'])
        assert(self._global_graph.nodes[node]['memory'] <= self._global_graph.nodes[node]['max_memory'])

    def _free_node_reference(self, node: str, cpu: int, memory: int) -> None:
        references = self._global_graph.nodes[node].get('references', [])
        for domain_id, node in references:
            d_node_data = self._domain_graphs[domain_id].nodes[node]
            d_node_data['cpu'] -= cpu
            d_node_data['memory'] -= memory

            hyper_node_data = self._hyper_graph.nodes[domain_id]
            hyper_node_data['cpu'] -= cpu
            hyper_node_data['memory'] -= memory

    def free_node_resources(self, cur_time: int, node: str, cpu: int, memory: int) -> None:
        self._global_graph.nodes[node]['cpu'] -= cpu
        self._global_graph.nodes[node]['memory'] -= memory
        self._free_node_reference(node, cpu, memory)
        LOG.debug(f"update history at t={cur_time}")
        self._res_hist.update_history(node, cur_time, {'cpu': cpu, 'memory': memory})
        if self._global_graph.nodes[node]['cpu'] < 0:
            LOG.debug(f"node {node}: cpu free error")
        if self._global_graph.nodes[node]['memory'] < 0:
            LOG.debug(f"node {node}: memory free error")

    def remove_node_schedule(self, node: str, cur_time: int):
        """
        remove all events for node with time >= cur_time
        """
        idx_to_remove = [i for i, event in enumerate(self._events.events)
                         if event.data.get('node') == node and event.t >= cur_time]
        for i in sorted(idx_to_remove, reverse=True):
            # print(f"removed event {self.events.events[i]}") # DEBUG
            self._events.pop(i)

    # asserting that conflicting events were deleted before
    def schedule_node_resources(self, node: str,
                               tasks_states: dict[str, TaskExecution],
                               tasks_schedule: dict[str, list[tuple[int, int]]]):
        cpu = self._global_graph.nodes[node]['max_cpu']
        for task_id, task_schedule in tasks_schedule.items():
            task_state = tasks_states[task_id]
            task = task_state.task
            for i, (t1, t2) in enumerate(task_schedule):
                assert(t1 >= task_state.arrival_time)
                memory = task.memory
                self._events.add(Event(t1, 'resume_task', {'node': node, 'task_id': task.task_id}))
                self._events.add(Event(t1, 'reserve_node_resource', {'node': node, 'cpu': cpu, 'memory': memory}))
                self._events.add(Event(t2, 'free_node_resource', {'node': node, 'cpu': cpu, 'memory': memory}))
                if i != len(task_schedule) - 1:
                    self._events.add(Event(t2, 'pause_task', {'node': node, 'task_id': task.task_id}))
                                                             # 'until': task_schedule[i+1][0]}))
                else:
                    self._events.add(Event(t2, 'finish_task', {'node': node, 'task_id': task.task_id}))
                # print(f"added event at t={t1}: +{cpu}, +{memory}") # DEBUG
                # print(f"added event at t={t2}: -{cpu}, -{memory}") # DEBUG

