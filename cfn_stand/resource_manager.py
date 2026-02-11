import copy
import networkx
import bisect
import numpy as np
from cfn_stand.history import HistoryTracker
from typing import Any, Optional
from math import ceil
from collections import defaultdict
from cfn_stand.paths.base import BasePathCalculator
from cfn_stand.data_structures.tasks import Task
from cfn_stand.data_structures.paths import GraphPathElement
from cfn_stand.resource_history import ResourceHistory, PenaltyHistory
from cfn_stand.edf_scheduler import make_schedule, edf_is_schedulable
from cfn_stand.utils import get_task_fraction
from logging import getLogger

INF_NUM = 1e15

LOG = getLogger(__name__)

TasksSchedule = dict[str, list[tuple[int, int]]]
Path = list[GraphPathElement]


class TaskExecution(object):
    """
    Calculates how many cpu cycles of a task on a node were executed at any moment inside particular time interval.
    This time interval is
    FROM the moment the task was paused last time (or arrived on node, if wasn't paused yet)
    TO any moment in future ASSUMING it won't be paused more.
    If it's paused once more since the interval start, then the object data needs to be updated by pause_task method,
    after which calculation of cycles count will be correct for timestamps since the new pause time.
    So the object contains only the following data:
    continue_time timestamp and the number of cpu cycles remaining to execute at continue_time
    (and arrival_time timestamp, not used for calculation of remained cpu cycles).
    """

    def __init__(self, task: Task, node_cpu: float, arrival_time: int,
                 continue_time: Optional[int] = None, cpu_remained: Optional[int] = None):
        self.task = task
        self.node_cpu_ms = node_cpu
        self.arrival_time = arrival_time
        self.continue_time = continue_time

        # how many cpu cycles remaining at continue_time
        self.cpu_remained = cpu_remained if cpu_remained is not None else task.cpu

        # calculated as if the task won't pause since continue_time.
        # if it will, then end_time is recalculated after each pause.
        if continue_time is None:
            self.end_time = None
        else:
            self.end_time = self.continue_time + ceil(self.cpu_remained / self.node_cpu_ms)

    def cpu_remained_at(self, t: int) -> int:
        """
        Returns how many cpu cycles will be remained at time t (assuming no pauses occur since continue_time)
        """
        if self.continue_time is None or t <= self.continue_time:
            return self.cpu_remained
        elif t >= self.end_time:
            return 0
        else:
            return ceil(self.cpu_remained - (t - self.continue_time) * self.node_cpu_ms)  # node_cpu is in cycles/ms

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
    'current_bandwidth': 0
}

DEFAULT_NODE_ATTRIBUTES = {
    'cpu': 0,
    'memory': 0,
}

FORBIDDEN_DOMAIN_NAMES = ['hyper', 'transit', 'global']


class ResourceManager:
    def __init__(self, path_calculator: BasePathCalculator, max_part_estimation_steps=4):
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
        self.max_event_time = 0
        self.latest_task_spawn = 0
        self.latest_task_deadline = 0

        # ResourceHistory class object, initialized in initialize_topology
        self._res_hist: Optional[ResourceHistory] = None

        self._penalty_hist = PenaltyHistory()

        self.max_part_estimation_steps = max_part_estimation_steps
        self.memory_fail = 0
        self.transfer_fail = 0
        self.deadline_fail = 0
        self.fail_tracker = HistoryTracker()
        self._last_schedule_cache = None
        self._last_schedule_cache_key = None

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
    def penalty_history(self):
        return self._penalty_hist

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

    @staticmethod
    def _make_task_cache_key(task: Task):
        return (
            task.task_id,
            task.start_time,
            task.cpu,
            task.memory,
            task.size,
            task.max_response,
            bool(getattr(task, "splittable", False)),
        )

    def get_schedule_cache(self, task: Task):
        key = self._make_task_cache_key(task)
        if key != self._last_schedule_cache_key:
            return None
        return self._last_schedule_cache

    def get_hyper_graph(self):
        self._calculate_hyper_graph_resources()
        return self._hyper_graph

    def get_hyper_node_domain_id(self, node):
        return self._hyper_graph.nodes[node]['domain_id']

    def get_transit_graph(self):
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

    def _remove_edge_reference(self, start, end, index, ref_graph, ref_start, ref_end, ref_index):
        try:
            ref_list = self._global_graph.edges[start, end, index]['references']
        except KeyError:
            LOG.warning(f'attempt to remove reference {(ref_graph, ref_start, ref_end, ref_index)} '
                        f'from empty set on edge {start, end, index}')
            return
        ref_list.remove((ref_graph, ref_start, ref_end, ref_index))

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

                try:
                    old_reference = self._transit_graph.edges[start, end, 0]['reference']
                except KeyError:
                    old_reference = []
                for elem in old_reference:
                    self._remove_edge_reference(elem.from_, elem.to_, elem.index,
                                                ref_graph='transit', ref_start=start, ref_end=end, ref_index=0)

                # minimum total bandwidth on the path
                # also make references in global graph in the same pass
                min_bw = None
                for elem in edge_path:
                    bw = domain_graph.edges[elem.from_, elem.to_, elem.index]['bandwidth']
                    if min_bw is None or bw < min_bw:
                        min_bw = bw

                    self._add_edge_reference('transit',
                                             elem.from_, elem.to_, elem.index,
                                             ref_start=start, ref_end=end, ref_index=0)

                try:
                    edge_data = self._transit_graph.edges[start, end, 0]
                except KeyError:
                    self._transit_graph.add_edge(
                        start, end, key=0, bandwidth=min_bw, current_bandwidth=0, reference=edge_path)
                else:
                    edge_data['bandwidth'] = min_bw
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
        self.fail_tracker.add_value("failures_deadline_mem_transfer",
                                    [self.deadline_fail, self.memory_fail, self.transfer_fail])
        if edge_attributes is None:
            edge_attributes = list(DEFAULT_EDGE_ATTRIBUTES.keys())
        if type(edge_attributes) != list:
            edge_attributes = [edge_attributes]
        if node_attributes is None:
            node_attributes = list(DEFAULT_NODE_ATTRIBUTES.keys())
        if type(node_attributes) != list:
            node_attributes = [node_attributes]
        for _, node_data in self._global_graph.nodes(data=True):
            for attribute in node_attributes:
                node_data[attribute] = DEFAULT_NODE_ATTRIBUTES[attribute]
        for _, node_data in self._global_graph.nodes(data=True):
            for attribute in node_attributes:
                node_data[attribute] = DEFAULT_NODE_ATTRIBUTES[attribute]
        for _, node_data in self._hyper_graph.nodes(data=True):
            for attribute in node_attributes:
                node_data[attribute] = DEFAULT_NODE_ATTRIBUTES[attribute]
        for _, node_data in self._transit_graph.nodes(data=True):
            for attribute in node_attributes:
                node_data[attribute] = DEFAULT_NODE_ATTRIBUTES[attribute]
        for domain_graph in self._domain_graphs.values():
            for _, node_data in domain_graph.nodes(data=True):
                for attribute in node_attributes:
                    node_data[attribute] = DEFAULT_NODE_ATTRIBUTES[attribute]
        for _, _, edge_data in self._global_graph.edges(data=True):
            for attribute in edge_attributes:
                edge_data[attribute] = DEFAULT_EDGE_ATTRIBUTES[attribute]
        for _, _, edge_data in self._hyper_graph.edges(data=True):
            for attribute in edge_attributes:
                edge_data[attribute] = DEFAULT_EDGE_ATTRIBUTES[attribute]
        for _, _, edge_data in self._transit_graph.edges(data=True):
            for attribute in edge_attributes:
                edge_data[attribute] = DEFAULT_EDGE_ATTRIBUTES[attribute]
        for domain_graph in self._domain_graphs.values():
            for _, _, edge_data in domain_graph.edges(data=True):
                for attribute in edge_attributes:
                    edge_data[attribute] = DEFAULT_EDGE_ATTRIBUTES[attribute]
        self._events = Events()
        self.tasks_exec = defaultdict(dict)
        self._res_hist = ResourceHistory(self.get_global_graph())
        self._penalty_hist = PenaltyHistory()
        self.memory_fail = 0
        self.transfer_fail = 0
        self.deadline_fail = 0
        self.fail_tracker.end_iteration()
        self._last_schedule_cache = None
        self._last_schedule_cache_key = None

    def _calculate_transit_maximum_occupied_bandwidth(self, edge_path):
        max_bw = None
        for elem in edge_path:
            bw = self._global_graph.edges[elem.from_, elem.to_, elem.index]['current_bandwidth']
            if max_bw is None or bw > max_bw:
                max_bw = bw

        return max_bw

    def get_global_link_traffic(self):
        return self._get_link_traffic('global')

    def get_transit_link_traffic(self):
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

    def get_node_earliest_deadline(self, node, cur_time):
        """
        get timestamp (relative to cur_time) of earliest deadline among tasks on node that are not finished yet
        """
        try:
            return min((task_exec.task.start_time + task_exec.task.max_response - cur_time
                        for task_exec in self.tasks_exec[node].values()
                        if task_exec.cpu_remained_at(cur_time) > 0))
        except ValueError:
            # node schedule is empty
            return 1e8  # TODO something related to experiment

    def prepare_scheduler_input(self,
                                schedule_start_time: int,
                                task_remainders: list[TaskExecution]) -> list[tuple[str, int, int, int]]:
        """
        task_remainders: task execution data for all tasks that were assigned to considered node
        (excluding some finished tasks).
        Task data is up-to-date for t = schedule_start_time (unless the time is specified in field description,
        like cpu_remained).
        Returns all remainders of tasks from task_remainders by moment schedule_start_time in format
        list[(task_id, arrival_timestamp, execution_duration, deadline_timestamp)].
        """
        tasks_data = []
        # tasks_exec_time_remained = defaultdict(int)
        for task_execution in task_remainders:
            task = task_execution.task
            cpu_remained = task_execution.cpu_remained_at(schedule_start_time)
            execution_duration = ceil(cpu_remained / task_execution.node_cpu_ms)
            deadline_time = task.start_time + task.max_response
            tasks_data.append((task.task_id, task_execution.arrival_time, execution_duration, deadline_time))
        return tasks_data

    def _prepare_scheduler_arrays(self, schedule_start_time: int,
                                  task_remainders: list[TaskExecution]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(task_remainders)
        arrivals = np.empty(n, dtype=np.int64)
        exec_durs = np.empty(n, dtype=np.int64)
        deadlines = np.empty(n, dtype=np.int64)
        for i, task_execution in enumerate(task_remainders):
            task = task_execution.task
            cpu_remained = task_execution.cpu_remained_at(schedule_start_time)
            exec_dur = ceil(cpu_remained / task_execution.node_cpu_ms)
            arrivals[i] = int(task_execution.arrival_time)
            exec_durs[i] = int(exec_dur)
            deadlines[i] = int(task.start_time + task.max_response)
        return arrivals, exec_durs, deadlines

    def _edf_schedulable_fast(self, schedule_start_time: int, task_remainders: list[TaskExecution]) -> bool:
        arrivals, exec_durs, deadlines = self._prepare_scheduler_arrays(schedule_start_time, task_remainders)
        order = np.argsort(deadlines)
        return bool(edf_is_schedulable(arrivals[order], exec_durs[order], deadlines[order], schedule_start_time))

    def _schedule_transfer_and_execution_fast(self, task: Task, task_dst: str, path: Optional[Path], cur_time: int,
                                              bandwidth_fraction: float = 1.0,
                                              bandwidth_to_take: Optional[int] = None) \
            -> tuple[Optional[int], Optional[int], dict]:
        constraints_details = {}

        available_bandwidth = self.calculate_available_bandwidth(path)
        if bandwidth_to_take is None:
            taken_bandwidth = available_bandwidth * bandwidth_fraction
        else:
            taken_bandwidth = bandwidth_to_take
        transfer_time = self.calculate_transfer_time(task, taken_bandwidth, path)
        constraints_details['path_not_found'] = (transfer_time is None)

        if transfer_time is None:
            self.transfer_fail += 1
            return None, None, constraints_details

        arrival_time = cur_time + transfer_time
        if arrival_time > task.start_time + task.max_response:
            self.transfer_fail += 1
            constraints_details['not_schedulable'] = True
            constraints_details['arrival_not_schedulable'] = True
            return arrival_time, None, constraints_details

        node_tasks = self.tasks_exec[task_dst]
        task_exec = TaskExecution(task, self._global_graph.nodes[task_dst]['max_cpu'], arrival_time=arrival_time)
        node_tasks_extended = list(node_tasks.values())
        node_tasks_extended.append(task_exec)

        schedulable = self._edf_schedulable_fast(cur_time, node_tasks_extended)
        constraints_details['not_schedulable'] = not schedulable
        if schedulable:
            constraints_details['deadline_miss'] = 0
            end_time = arrival_time
        else:
            self.deadline_fail += 1
            end_time = None
        return arrival_time, end_time, constraints_details

    def _deploy_task_fast(self, cur_time, task: Task, task_dst: str, path: Optional[Path] = None,
                          bandwidth_fraction: float = 1.0,
                          bandwidth_to_take: Optional[int] = None) \
            -> tuple[bool, dict, Optional[float], Optional[int], Optional[int]]:
        constraints_details = {'placed': False}
        max_fraction = None
        available_bandwidth = self.calculate_available_bandwidth(path)

        memory_left = self._global_graph.nodes[task_dst]['max_memory'] - (
                self._global_graph.nodes[task_dst]['memory'] + task.memory)
        if memory_left < 0:
            self.memory_fail += 1
        constraints_details['memory_overload'] = max(0, -memory_left)
        constraints_details['memory_overload_ratio'] = max(0, -memory_left) / self._global_graph.nodes[task_dst][
            'max_memory']
        if memory_left < 0:
            if max_fraction is None:
                max_fraction = 0.0
            return False, constraints_details, max_fraction, available_bandwidth, None

        if task.splittable:
            max_fraction = self.estimate_max_task_part(task, task_dst, path, cur_time)
            constraints_met = max_fraction >= 1.0
            if max_fraction is None:
                max_fraction = 0.0
            return constraints_met, constraints_details, max_fraction, available_bandwidth, None

        arrival_time, end_time, constraints_details_add = self._schedule_transfer_and_execution_fast(
            task, task_dst, path, cur_time,
            bandwidth_fraction=bandwidth_fraction,
            bandwidth_to_take=bandwidth_to_take
        )
        constraints_details.update(constraints_details_add)
        constraints_met = (arrival_time is not None) and (end_time is not None)

        if max_fraction is None:
            max_fraction = 0.0
        return constraints_met, constraints_details, max_fraction, available_bandwidth, end_time

    def schedule_transfer_and_execution(self, task: Task, task_dst: str, path: Optional[Path], cur_time: int,
                                        bandwidth_fraction: float = 1.0,
                                        bandwidth_to_take: Optional[int] = None,
                                        calculate_penalty: bool = True) \
            -> tuple[Optional[int], Optional[int], int,
            Optional[dict[str, TaskExecution]], Optional[TasksSchedule], dict]:
        """
        This just constructs a schedule of task transfer and execution as data, doesn't schedule
        any events in event manager.
        returns: arrival timestamp,
                 finish timestamp (of execution),
                 taken bandwidth of each link,
                 task states (extended with new task),
                 tasks schedule,
                 details on meeting each constraint (more brief if calculate_penalty=False).
        bandwidth_fraction is which fraction of available bandwidth on the path the task would take
                           (ignored if bandwidth_to_take is specified).
        bandwidth_to_take (if specified) is how much bandwidth on the path the task would take.
        """
        constraints_details = {}

        # calculating task arrival time on dst node
        available_bandwidth = self.calculate_available_bandwidth(path)
        if bandwidth_to_take is None:
            taken_bandwidth = available_bandwidth * bandwidth_fraction
        else:
            taken_bandwidth = bandwidth_to_take
        transfer_time = self.calculate_transfer_time(task, taken_bandwidth, path)
        constraints_details['path_not_found'] = (transfer_time is None)

        if transfer_time is None:
            LOG.debug(f"CONSTRAINTS: path not found")
            self.transfer_fail += 1
            if calculate_penalty:
                arrival_time = cur_time
                arrival_time_return = None
            else:
                # no need to build task execution schedule
                return None, None, 0, None, None, constraints_details
        else:
            arrival_time = cur_time + transfer_time
            arrival_time_return = arrival_time

        if arrival_time > task.start_time + task.max_response:
            LOG.debug(f'CONSTRAINTS: path does not allow the task to start on time')
            self.transfer_fail += 1
            constraints_details['not_schedulable'] = True
            constraints_details['arrival_not_schedulable'] = True
            if not calculate_penalty:
                return arrival_time_return, None, taken_bandwidth, None, None, constraints_details

        # constructing schedule
        node_tasks = self.tasks_exec[task_dst]
        node_tasks_extended = dict(node_tasks)
        node_tasks_extended[task.task_id] = TaskExecution(task, self._global_graph.nodes[task_dst]['max_cpu'],
                                                          arrival_time=arrival_time)
        tasks_data = self.prepare_scheduler_input(cur_time, list(node_tasks_extended.values()))
        # LOG.debug(f"node_tasks_extended list: {node_tasks_extended.keys()}")
        # LOG.debug(f"node tasks_data: {tasks_data}")
        # for k, v in node_tasks_extended.items():
        #     LOG.debug(f"task {k} state at t={cur_time}:")
        #     LOG.debug(f"{v.arrival_time}, {v.continue_time}, {v.node_cpu_ms}, {v.cpu_remained_at(cur_time)}")
        tasks_schedule, schedulable = make_schedule(cur_time, tasks_data, lazy=not calculate_penalty)
        # if schedulable or calculate_penalty:
        #     for k, v in tasks_schedule.items():
        #         LOG.debug(f"task {k} schedule: {v}")

        constraints_details['not_schedulable'] = not schedulable
        if schedulable:
            constraints_details['deadline_miss'] = 0

        if calculate_penalty:
            finish_time = tasks_schedule[task.task_id][-1][-1]
            time_left = task.start_time + task.max_response - finish_time
            constraints_details['deadline_miss'] = max(0, -time_left)

        if not schedulable:
            # deadline missed if we schedule this task
            self.deadline_fail += 1
            LOG.debug(f"CONSTRAINTS: deadlines missed")
            finish_time_return = None
        else:
            finish_time = tasks_schedule[task.task_id][-1][-1]
            finish_time_return = finish_time

        if arrival_time_return is None:
            finish_time_return = None

        return arrival_time_return, finish_time_return, taken_bandwidth, node_tasks_extended, \
            tasks_schedule, constraints_details

    def estimate_max_task_part(self, task: Task, task_dst: str, path: Optional[Path],
                               cur_time: int) -> float:
        fraction_numer = 1
        fraction_denom = 1
        max_fraction = 0.0
        for i in range(self.max_part_estimation_steps):
            fraction = fraction_numer / float(fraction_denom)
            task_part = get_task_fraction(task, fraction)
            arrival_time, finish_time, _ = self._schedule_transfer_and_execution_fast(
                task_part, task_dst, path, cur_time, bandwidth_fraction=fraction)
            if arrival_time is None:
                # no path
                # LOG.debug(f"EST.: task {task.task_id} on node {task_dst} max fraction is {0.0} (no path)")
                return 0.0
            fraction_denom *= 2
            fraction_numer *= 2
            if finish_time is None:
                # not schedulable, try smaller fraction of task
                # LOG.debug(f"EST.: task {task.task_id} on node {task_dst} fraction {fraction}: FALSE")
                fraction_numer -= 1
            else:
                # schedulable, try bigger fraction of task
                # LOG.debug(f"EST.: task {task.task_id} on node {task_dst} fraction {fraction}: TRUE")
                if fraction > max_fraction:
                    max_fraction = fraction
                if fraction_denom == fraction_numer:
                    return 1.0
                fraction_numer += 1
        return max_fraction

    def deploy_task(self, cur_time, task: Task, task_dst: str, path: Optional[Path] = None,
                    bandwidth_fraction: float = 1.0,
                    bandwidth_to_take: Optional[int] = None,
                    calculate_penalty=True,
                    deploy=True) -> tuple[bool, dict, Optional[float], Optional[int], Optional[int]]:
        """
        Check if constraints for deploying task at node task_dst are met, and if true, deploy it.
        return: bool whether constraints are met,
                details on meeting constraints (more brief if calculate_penalty=False),
                max_fraction (if task.splittable and deploy = False),
                available bandwidth on path before deploying,
                task finish time
        If deploy = False, then deployment isn't done.
        If calculate_penalty = False, then constraints are checked until first violation, so there will be less
           information in constraints_details.
           (penalty ISN'T calculated in this function anymore though, the name of this parameter is outdated)
        If task.splittable = False, then max_fraction = None.
        If task.splittable = True and deploy = False, then maximum fraction of task that meets the constraints is
        returned as max_fraction.
        If task.splittable = True and deploy = True, then input task's cpu and size are interpreted as a fraction
        to be deployed, and max_fraction calculation isn't done.
        Maximum fraction is estimated from below in config->max_part_estimation_steps steps of binary search,
        with precision = 1/2^max_part_estimation_steps. When estimating this fraction, we take
        the same fraction of available bandwidth on the path.

        Task will take bandwidth_fraction (in [0.0, 1.0]) of available bandwidth on the found path,
        or bandwidth_to_take bandwidth if specified.
        """
        LOG.debug(f"{'DEPLOYING' if deploy else 'CHECKING'} task {task.task_id} at t={task.start_time} "
                  f"(max_response={task.max_response}, cpu={task.cpu}, memory={task.memory}, size={task.size}) "
                  f"from SRC {task.start_node} to DST {task_dst}")
        LOG.debug(f"node {task_dst}: max_cpu = {self._global_graph.nodes[task_dst]['max_cpu']}, "
                  f"memory = {self._global_graph.nodes[task_dst]['memory']} / "
                  f"{self._global_graph.nodes[task_dst]['max_memory']}")

        constraints_details = {}
        constraints_details['placed'] = False
        max_fraction = None
        available_bandwidth = None
        end_time = None
        if not deploy:
            available_bandwidth = self.calculate_available_bandwidth(path)

        # checking memory constraints
        # In current implemented behavior, occupied memory on node is equal to memory of currently executing task,
        # not regarding any other tasks placed on this node and not finished yet
        # (i.e. waiting on node or transferring to node).
        # TODO implement behavior where occupied memory is sum of all tasks currently placed (even if not arrived yet)
        # and not finished on this node.

        memory_left = self._global_graph.nodes[task_dst]['max_memory'] - (
                self._global_graph.nodes[task_dst]['memory'] + task.memory)
        # memory_left = self._global_graph.nodes[task_dst]['max_memory'] - task.memory
        constraints_met = True
        if memory_left < 0:
            constraints_met = False
            self.memory_fail += 1
            LOG.debug(f"CONSTRAINTS: overload by memory {-memory_left}")
            # if deploy:
            #     LOG.info(f"CONSTRAINTS task {task.task_id}: overload by memory {-memory_left}")
        constraints_details['memory_overload'] = max(0, -memory_left)
        constraints_details['memory_overload_ratio'] = max(0, -memory_left) / self._global_graph.nodes[task_dst][
            'max_memory']

        if not constraints_met and not calculate_penalty:
            if deploy:
                LOG.debug(f"DROPPING task {task.task_id}")
            if max_fraction is None:
                max_fraction = 0.
            return constraints_met, constraints_details, max_fraction, available_bandwidth, end_time

        # scheduling transfer and execution intervals
        if not deploy and task.splittable:
            # scheduling transfer and execution intervals for different task fractions to find the max
            # fitting task fraction
            max_fraction = self.estimate_max_task_part(task, task_dst, path, cur_time)
            if max_fraction < 1.:
                constraints_met = False
                LOG.debug(f"CONSTRAINTS: max_fraction < 1.0")
        else:
            # either task is non-splittable, or deploy=True (in the latter case we treat it as non-splittable as well,
            # though we don't call this function with deploy=True for a splittable task anyway)
            transfer_end_time, end_time, taken_bandwidth, \
                node_tasks_extended, tasks_schedule, constraints_details_add = self.schedule_transfer_and_execution(
                task, task_dst, path, cur_time, bandwidth_fraction=bandwidth_fraction,
                bandwidth_to_take=bandwidth_to_take, calculate_penalty=calculate_penalty)
            if transfer_end_time is None or end_time is None:
                constraints_met = False
                LOG.debug(f"CONSTRAINTS: no path or not schedulable")
                # if deploy:
                #     if constraints_details_add.get('path_not_found', False):
                #         LOG.info(f"CONSTRAINTS task {task.task_id}: no path")
                #     if constraints_details_add.get('not_schedulable', False):
                #         if constraints_details_add.get('arrival_not_schedulable', False):
                #             LOG.info(f"CONSTRAINTS task {task.task_id}: not schedulable (arrival)")
                #         else:
                #             LOG.info(f"CONSTRAINTS task {task.task_id}: not schedulable")
            constraints_details.update(constraints_details_add)
            # LOG.debug(f"task {task.task_id} full schedule: {task.start_time}, {transfer_end_time}, {end_time}, "
            #           f"{task.start_time} + {task.max_response}")

        if not constraints_met and not calculate_penalty:
            if deploy:
                LOG.debug(f"DROPPING task {task.task_id}")
            if max_fraction is None:
                max_fraction = 0.
            return constraints_met, constraints_details, max_fraction, available_bandwidth, end_time

        if not constraints_met and deploy:
            LOG.debug(f"DROPPING task {task.task_id}")

        # reserving links and node resources for task
        if deploy and constraints_met:
            # reserving links to transfer task to task_dst
            for elem in path:
                self.reserve_link_bandwidth(elem, taken_bandwidth, transfer_end_time)
                LOG.debug(f"reserve link ({elem.from_} -> {elem.to_})[{elem.index}] by bw {taken_bandwidth} "
                          f"at t={cur_time} until {transfer_end_time}")
            # reserving node resources for task execution
            LOG.debug(f"reserve node {task_dst} resources: "
                      f"memory ({self._global_graph.nodes[task_dst]['memory']} + {task.memory}) / "
                      f"{self._global_graph.nodes[task_dst]['max_memory']} "
                      f"for some time within [{transfer_end_time}, {end_time}]")
            self.remove_node_schedule(task_dst, cur_time)
            self._events.add(Event(cur_time, 'clear_node_cpu', {'node': task_dst}))
            self._events.add(Event(cur_time, 'reserve_node_resource',
                                   {'node': task_dst, 'cpu': 0, 'memory': task.memory}))
            self.update_task_exec_states(task_dst, cur_time, node_tasks_extended)
            self.schedule_node_resources(task_dst, node_tasks_extended, tasks_schedule)
            constraints_details['placed'] = True
        if max_fraction is None:
            max_fraction = 0.
        return constraints_met, constraints_details, max_fraction, available_bandwidth, end_time

    def update_task_exec_states(self, node: str, cur_time: int,
                                task_exec_states_extended: dict[str, TaskExecution]):
        node_tasks_exec = self.tasks_exec[node]
        for task_id, task_exec in task_exec_states_extended.items():
            if task_id not in node_tasks_exec:
                node_tasks_exec[task_id] = task_exec
            else:
                task_exec = node_tasks_exec[task_id]
            task_exec.pause_task(cur_time)

    def find_path(self, source, destination) -> Path:
        return self._path_calculator.calculate(
            self.get_global_graph(), self.get_transit_graph(), self._domain_graphs,
            source, destination
        )

    def calculate_available_bandwidth(self, path):
        if path is None:
            return 0
        if not path:
            # empty path means source == destination
            return float('inf')
        return path[0].capacity

    def calculate_transfer_time(self, task: Task, taken_bandwidth: int, path: Optional[Path]) -> Optional[int]:
        if path is None:
            return None
        if not path:
            return 0
        if taken_bandwidth > 0:
            transfer_time = ceil(task.size / taken_bandwidth)
        else:
            transfer_time = None
        return transfer_time

    def calculate_all_transfer_times(self, task: Task) -> dict[str, tuple[int, Path]]:
        all_paths = self._path_calculator.calculate_all(
            self.get_global_graph(), self.get_transit_graph(), self._domain_graphs,
            task.start_node
        )
        for destination, path in all_paths.items():
            transfer_time = self.calculate_transfer_time(task, self.calculate_available_bandwidth(path), path)
            # noinspection PyTypeChecker
            all_paths[destination] = (transfer_time, path)

        # noinspection PyTypeChecker
        return all_paths

    def calculate_all_end_times(
            self, task: Task, all_paths: dict[str, tuple[int, list[GraphPathElement]]]) -> dict[str, int]:
        end_times = {}
        schedule_cache = {}
        for node in self._global_node_sequence:
            _, path = all_paths[node]
            arrival_time, end_time, _, _, _, constraints_details = self.schedule_transfer_and_execution(
                task, node, path, task.start_time, calculate_penalty=False)
            if end_time is None:
                end_times[node] = task.start_time + task.max_response + 1  # TODO something better?
            else:
                end_times[node] = end_time
            schedule_cache[node] = {
                "arrival_time": arrival_time,
                "end_time": end_time,
                "constraints": constraints_details,
            }
        self._last_schedule_cache = schedule_cache
        self._last_schedule_cache_key = self._make_task_cache_key(task)
        return end_times

    def update_time_bounds(self, spawned_task: Task):
        self.latest_task_spawn = max(self.latest_task_spawn,
                                     spawned_task.start_time)
        self.latest_task_deadline = max(self.latest_task_deadline,
                                        spawned_task.start_time + spawned_task.max_response)

    def perform_events(self, current_time) -> None:
        while len(self._events.events) > 0 and self._events.events[0].t <= current_time:
            event = self._events.events[0]
            if event.t > self.max_event_time:
                self.max_event_time = event.t

            if event.event_type == 'free_node_resource':
                LOG.debug(f"EVENT t={event.t}: free_node_resources({event.data['node']}, {event.data['cpu']}, "
                          f"{event.data['memory']})")
                self.free_node_resources(event.t, event.data['node'], event.data['cpu'], event.data['memory'])
            elif event.event_type == 'reserve_node_resource':
                LOG.debug(f"EVENT t={event.t}: reserve_node_resources({event.data['node']}, {event.data['cpu']}, "
                          f"{event.data['memory']})")
                self.reserve_node_resources(event.t, event.data['node'], event.data['cpu'], event.data['memory'])
            elif event.event_type == 'clear_node_cpu':
                node = event.data['node']
                self.free_node_resources(
                    event.t, node, self._global_graph.nodes[node]['cpu'], 0)
            elif event.event_type == 'free_link':
                LOG.debug(f"EVENT t={event.t}: free link ({event.data['link'].from_} -> {event.data['link'].to_})"
                          f"[{event.data['link'].index}] bandwidth {event.data['bandwidth']}")
                self.free_link_bandwidth(event.data['link'], event.data['bandwidth'])
            elif event.event_type == 'resume_task':
                LOG.debug(f"EVENT t={event.t}: resume task on {event.data['node']}, task {event.data['task_id']}")
                self.tasks_exec[event.data['node']][event.data['task_id']].pause_task(event.t, event.t)
            elif event.event_type == 'pause_task':
                LOG.debug(f"EVENT t={event.t}: pause task on {event.data['node']}, task {event.data['task_id']}")
                self.tasks_exec[event.data['node']][event.data['task_id']].pause_task(event.t)
            elif event.event_type == 'finish_task':
                LOG.debug(
                    f"EVENT t={event.t}: finish task on {event.data['node']}, task {event.data['task_id']} "
                    f"(cpu_remained = "
                    f"{self.tasks_exec[event.data['node']][event.data['task_id']].cpu_remained_at(event.t)})")
                self.free_node_resources(event.t, event.data['node'], event.data['cpu'], event.data['memory'])
                self.tasks_exec[event.data['node']].pop(event.data['task_id'])
            else:
                raise ValueError("invalid event type: " + event.event_type)
            self._events.pop(0)
            # for node, node_data in self._global_graph.nodes(data=True):
            #     LOG.debug(f"\tnode {node}:, rsrc {node_data.get('cpu')}, {node_data.get('memory')}")
            # for i, j, m, edge_data in self._global_graph.edges(data=True, keys=True):
            #     LOG.debug(f"\tlink {(i, j, m)}: {edge_data['current_bandwidth']}")

    def perform_events_virtually(self, cur_time: int) -> tuple[ResourceHistory, int]:
        """
        without changing the environment state, creates a version of resource history as if we performed all events
        currently planned for future (which is schedules for all tasks deployed but not finished at the moment).
        returns: resource history version, last timestamp in it
        """
        virtual_res_hist = self._res_hist.copy()
        t = cur_time
        for event in self._events.events:
            if event.event_type == 'free_node_resource' or event.event_type == 'finish_task':
                # LOG.debug(f"VIRTUAL EVENT t={event.t}: free_node_resources({event.data['node']}, {event.data['cpu']}, "
                #           f"{event.data['memory']})")
                t = event.t
                node = event.data['node']
                latest_resource = virtual_res_hist.get_latest_value(node)
                new_cpu = latest_resource['cpu'] - event.data['cpu']
                new_memory = latest_resource['memory'] - event.data['memory']
                virtual_res_hist.update_history(node, event.t, {'cpu': new_cpu,
                                                                'memory': new_memory})
            elif event.event_type == 'reserve_node_resource':
                # LOG.debug(f"VIRTUAL EVENT t={event.t}: reserve_node_resources({event.data['node']}, {event.data['cpu']}, "
                #           f"{event.data['memory']})")
                t = event.t
                node = event.data['node']
                latest_resource = virtual_res_hist.get_latest_value(node)
                new_cpu = latest_resource['cpu'] + event.data['cpu']
                new_memory = latest_resource['memory'] + event.data['memory']
                virtual_res_hist.update_history(node, event.t, {'cpu': new_cpu,
                                                                'memory': new_memory})
            elif event.event_type == 'clear_node_cpu':
                t = event.t
                node = event.data['node']
                latest_resource = virtual_res_hist.get_latest_value(node)
                virtual_res_hist.update_history(node, event.t, {'cpu': 0,
                                                                'memory': latest_resource['memory']})
        return virtual_res_hist, t

    def _reserve_link_reference(self, link: GraphPathElement, bandwidth: int) -> None:
        references = self._global_graph.edges[link.from_, link.to_, link.index].get('references', [])
        for graph_type, start, end, index in references:
            if graph_type == 'hyper':
                self._hyper_graph.edges[start, end, index]['current_bandwidth'] += bandwidth
            elif graph_type == 'transit':
                try:
                    transit_reference = self._transit_graph.edges[start, end, index]['reference']
                except KeyError:
                    self._transit_graph.edges[start, end, index]['current_bandwidth'] += bandwidth
                else:
                    max_occupied_bw = self._calculate_transit_maximum_occupied_bandwidth(transit_reference)
                    self._transit_graph.edges[start, end, index]['current_bandwidth'] = max_occupied_bw
            else:
                self._domain_graphs[graph_type].edges[start, end, index]['current_bandwidth'] += bandwidth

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
        # LOG.debug(f"update history at t={cur_time}: node {node} -> cpu: {self._global_graph.nodes[node]['cpu']}, "
        #           f"memory: {self._global_graph.nodes[node]['memory']}")
        self._res_hist.update_history(node, cur_time, {'cpu': self._global_graph.nodes[node]['cpu'],
                                                       'memory': self._global_graph.nodes[node]['memory']})

        assert (self._global_graph.nodes[node]['cpu'] <= self._global_graph.nodes[node]['max_cpu'])
        assert (self._global_graph.nodes[node]['memory'] <= self._global_graph.nodes[node]['max_memory'])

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
        # LOG.debug(f"update history at t={cur_time}: node {node} -> cpu: {self._global_graph.nodes[node]['cpu']}, "
        #           f"memory: {self._global_graph.nodes[node]['memory']}")
        self._res_hist.update_history(node, cur_time, {'cpu': self._global_graph.nodes[node]['cpu'],
                                                       'memory': self._global_graph.nodes[node]['memory']})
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
            # LOG.debug(f"removed event {self.events.events[i]}")
            self._events.pop(i)

    def schedule_node_resources(self, node: str,
                                tasks_states: dict[str, TaskExecution],
                                tasks_schedule: TasksSchedule):
        """
        asserting that conflicting events were deleted before
        """
        cpu = self._global_graph.nodes[node]['max_cpu']

        # The schedule, represented as list of disjoint intervals of task execution in chronological order
        # in format: (t1, t2, task_id, last),
        # where 'last' is whether the task will be finished at the end of this interval.
        schedule_flat: list[tuple[int, int, str, bool]] = []

        for task_id, task_schedule in tasks_schedule.items():
            for i, (t1, t2) in enumerate(task_schedule):
                last = (i == len(task_schedule) - 1)
                schedule_flat.append((t1, t2, task_id, last))
        schedule_flat.sort(key=lambda x: x[0])

        for t1, t2, task_id, last in schedule_flat:
            task_state = tasks_states[task_id]
            task = task_state.task
            assert (t1 >= task_state.arrival_time)
            memory = task.memory
            self._events.add(Event(t1, 'resume_task', {'node': node, 'task_id': task.task_id}))
            self._events.add(Event(t1, 'reserve_node_resource', {'node': node, 'cpu': cpu, 'memory': 0}))
            self._events.add(Event(t2, 'free_node_resource', {'node': node, 'cpu': cpu, 'memory': 0}))
            if not last:
                self._events.add(Event(t2, 'pause_task', {'node': node, 'task_id': task.task_id}))
                # 'until': task_schedule[i+1][0]}))
            else:
                self._events.add(Event(t2, 'finish_task', {'node': node, 'task_id': task.task_id,
                                                           'cpu': 0, 'memory': memory}))
            # LOG.debug(f"added event at t={t1}: +{cpu}, +{memory}")
            # LOG.debug(f"added event at t={t2}: -{cpu}, -{memory}")

    def get_last_event_time(self) -> int:
        try:
            max_event_time = max(e.t for e in self._events.events)
        except ValueError:
            # all events have been processed
            max_event_time = 0
        return max(self.max_event_time, max_event_time)
