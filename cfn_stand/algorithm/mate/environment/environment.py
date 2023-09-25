import gin.tf
import copy
import numpy as np
import networkx as nx
from collections import defaultdict
from networkx.algorithms.shortest_paths import shortest_path
import itertools
import sys
from math import ceil
sys.path.append('./cfn_stand')

from cfn_stand.resource_manager import ResourceManager
from cfn_stand.data_structures import Task
from cfn_stand.history import HistoryTracker
from cfn_stand.algorithm.mate.environment.event_manager import Event, Events
from cfn_stand.resource_history import ResourceHistory
from cfn_stand.edf_scheduler import make_schedule
from cfn_stand.utils import get_task_fraction, divide_int, fit_task_fractions
from typing import Optional, Generator

from logging import getLogger
LOG = getLogger(__name__)

DEFAULT_EDGE_ATTRIBUTES = {
    # 'link_traffic': 0.0,
    'current_bandwidth': 0.0,
}

DEFAULT_NODE_ATTRIBUTES = {
    # 'increments': 1,
    # 'reductions': 1,
    # 'weight': 0.0,
    'cpu': 0.0,
    'memory': 0.0,
}

INF_NUM = 1e15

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
    def __init__(self, task: Task, node_cpu: float, arrival_time: int, continue_time: Optional[int] = None, cpu_remained: Optional[int] = None):
        self.task = task
        self.cpu_remained = cpu_remained if cpu_remained is not None else task.cpu # how many cpu ticks remaining at continue_time
        self.node_cpu_ms = node_cpu / 1e3
        self.arrival_time = arrival_time
        self.continue_time = continue_time
        # calculated as if the task won't pause since continue_time. if it will, then end_time is recalculated after each pause.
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

TasksSchedule = dict[str, list[tuple[int, int]]]
PathEdges = list[tuple[str, str, float]]

@gin.configurable
class Environment(object):
    def __init__(self,
                 resource_manager: ResourceManager,
                 current_topology,
                 phi_func,
                 cpu_to_states=True,
                 memory_to_states=True,
                 in_traffic_to_states=True,
                 out_traffic_to_states=True,
                 probs_to_states=False,
                 reward_magnitude='link_traffic',
                 base_reward='phi',
                 reward_computation='change',
                 constraints='zero_prob',
                 use_penalty=False,
                 max_part_estimation_steps=4
                 ):

        # self.traffic_profile = traffic_profile

        num_features = 0
        self.cpu_to_states = cpu_to_states
        if self.cpu_to_states:
            num_features += 1
        self.memory_to_states = memory_to_states
        if self.memory_to_states:
            num_features += 1
        self.in_traffic_to_states = in_traffic_to_states
        if self.in_traffic_to_states:
            num_features += 1
        self.out_traffic_to_states = out_traffic_to_states
        if self.out_traffic_to_states:
            num_features += 1
        self.probs_to_states = probs_to_states
        if self.probs_to_states:
            num_features += 2
        self.num_features = num_features

        self.reward_magnitude = reward_magnitude
        self.base_reward = base_reward
        self.reward_computation = reward_computation
        self.constraints = constraints
        self.use_penalty = use_penalty
        self.max_part_estimation_steps = max_part_estimation_steps
        self.generate_graph(current_topology)

        self._resource_manager = resource_manager
        self.tracker = HistoryTracker()
        self.phi_history = []
        self.phi = phi_func
        self.current_tasks: list[Task] = []
        self.events = Events()
        self.task_iter = self.task_sequence()

        self.tasks_exec: defaultdict[str, dict[str, TaskExecution]] = defaultdict(dict)
        self.res_hist = ResourceHistory(self.G)

    def task_sequence(self) -> Generator[Task, None, None]:
        for task in self.current_tasks:
            yield task
        yield None

    def set_current_tasks(self, current_tasks):
        self.current_tasks = sorted(current_tasks, key=lambda task: task.start_time)
        self.task_iter = self.task_sequence()

    def generate_graph(self, graph):
        self.n_nodes = graph.number_of_nodes()
        self.n_links = graph.number_of_edges()
        self.cpu_remained: dict[str, int] = {}
        self.memory_remained: dict[str, int] = {}
        self.in_free_links: dict[str, float] = {} # number of free incoming links to a node
        self.out_free_links: dict[str, float] = {} # number of free outcoming links from a node
        self.link_traffic = [0.0] * self.n_links

        self.node_labels: dict[int, str] = {}
        self.node_indices: dict[str, int] = {}
        idx = 0
        link_ids_dict = {}
        cur_node_idx = 0
        for i in graph.nodes:
            graph.nodes[i]['cpu'] = 0
            graph.nodes[i]['memory'] = 0
            assert(graph.nodes[i].get('max_cpu') is not None)
            assert(graph.nodes[i].get('max_memory') is not None)
            self.node_labels[cur_node_idx] = i
            self.node_indices[i] = cur_node_idx
            cur_node_idx += 1
        for i, j, m in graph.edges:
            graph[i][j][m]['label'] = graph[i][j][m]['id']
            graph[i][j][m]['id'] = idx
            graph[i][j][m]['link_traffic'] = 0.0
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

    def _generate_link_indices_and_adjacencies(self, G):
        # assuming G doesn't have a 'graph_data' node yet
        incoming_links = []
        outcoming_links = []
        for i in G.nodes:
            for j in G.neighbors(i):
                incoming_link_id = G[i][j][0]['id']
                for k in G.neighbors(j):
                    outcoming_link_id = G[j][k][0]['id']
                    incoming_links.append(incoming_link_id)
                    outcoming_links.append(outcoming_link_id)
        return incoming_links, outcoming_links

    def _generate_node_adjacencies(self, G):
        # assuming G doesn't have a 'graph_data' node yet
        incoming_nodes = []
        outcoming_nodes = []
        for i in G.nodes:
            for j in G.neighbors(i):
                incoming_nodes.append(self.node_indices[i])
                outcoming_nodes.append(self.node_indices[j])
        return incoming_nodes, outcoming_nodes

    def _get_link_traffic(self):
        # nodes_in_total_traffic = defaultdict(float)
        # nodes_n_in_links = defaultdict(int)
        # nodes_out_total_traffic = defaultdict(float)
        # nodes_n_out_links = defaultdict(int)
        nodes_in_free_links = defaultdict(float)
        nodes_out_free_links = defaultdict(float)
        for i, j, m, edge_data in self.G.edges(keys=True, data=True):
            # traffic = edge_data['link_traffic']
            traffic = edge_data['current_bandwidth'] / float(edge_data['bandwidth'])
            self.link_traffic[self.G[i][j][m]['id']] = traffic
            nodes_in_free_links[j] += (traffic < 1.0)
            nodes_out_free_links[i] += (traffic < 1.0)
        #     nodes_in_total_traffic[j] += traffic
        #     nodes_n_in_links[j] += 1
        #     nodes_out_total_traffic[i] += traffic
        #     nodes_n_out_links[i] += 1
        for i in self.nodes:
            self.in_free_links[i] = nodes_in_free_links.get(i) or 0.0
            self.out_free_links[i] = nodes_out_free_links.get(i) or 0.0
        #     if nodes_n_in_links.get(i) is not None:
        #         self.in_mean_traffic[i] = nodes_in_total_traffic[i] / nodes_n_in_links[i]
        #     else:
        #         self.in_mean_traffic[i] = 0.0
        #     if nodes_n_out_links.get(i) is not None:
        #         self.out_mean_traffic[i] = nodes_out_total_traffic[i] / nodes_n_out_links[i]
        #     else:
        #         self.out_mean_traffic[i] = 0.0

    def _get_node_resources(self):
        for i in self.nodes:
            self.cpu_remained[i] = self.G.nodes[i]['max_cpu'] - self.G.nodes[i]['cpu']
            self.memory_remained[i] = self.G.nodes[i]['max_memory'] - self.G.nodes[i]['memory']

    def _get_path_metric(self):
        # link_traffic == 0.0 => path_metric = 1.0
        # link_traffic == 1.0 => path_metric = INF_NUM
        for i, j, m, edge_data in self.G.edges(keys=True, data=True):
            link_traffic = edge_data['current_bandwidth'] / float(edge_data['bandwidth'])
            self.G[i][j][m]['path_metric'] = INF_NUM if link_traffic == 1. else 1. / (1. - link_traffic + 1e-3)

    def _reset_graph_attributes(self, edge_attributes=None, node_attributes=None):
        if edge_attributes is None:
            edge_attributes = list(DEFAULT_EDGE_ATTRIBUTES.keys())
        if type(edge_attributes) != list:
            edge_attributes = [edge_attributes]
        if node_attributes is None:
            node_attributes = list(DEFAULT_NODE_ATTRIBUTES.keys())
        if type(node_attributes) != list:
            node_attributes = [node_attributes]
        for i in self.nodes:
            for attribute in node_attributes:
                self.G.nodes[i][attribute] = copy.deepcopy(DEFAULT_NODE_ATTRIBUTES[attribute])
        for i, j, m in self.G.edges:
            for attribute in edge_attributes:
                self.G[i][j][m][attribute] = copy.deepcopy(DEFAULT_EDGE_ATTRIBUTES[attribute])

    def weights_to_fractions(self, weights_numpy: np.ndarray, max_fractions: list[float]):
        min_fraction_thres = 0.05  # TODO configurable ?
        fractions = weights_numpy / weights_numpy.sum()
        fractions[fractions <= min_fraction_thres] = 0
        fractions = fractions / fractions.sum()

        # change fractions so they are less or equal than max_fractions
        fractions = fit_task_fractions(fractions, max_fractions)
        return fractions

    def check_constraints(self, action_value: int, task: Task, last=False) -> tuple[bool, int, Optional[float]]:
        """
        action_value = destination node for task
        return: constraints_met (bool), penalty (non-negative integer), max_fraction (if task.splittable)
        """
        decision_delay = 50 # TODO move in different place
        task_dst = self.node_labels[action_value]
        cur_time = task.start_time
        self.perform_events(cur_time)
        # self.clean_task_exec_states(task_dst, cur_time)
        # cur_time += decision_delay
        constraints_met, _, max_fraction = self.deploy_task(cur_time, task, task_dst,
                                                            calculate_penalty=False, deploy=False)
        return constraints_met, _, max_fraction

    def step(self, action_value: int, task, last=False):
        """
        action_value = destination node for task
        """
        decision_delay = 50  # TODO move in different place
        task_dst = self.node_labels[action_value]
        cur_time = task.start_time
        self.perform_events(cur_time)
        # self.clean_task_exec_states(task_dst, cur_time)
        # cur_time += decision_delay
        constraints_met, penalty, _ = self.deploy_task(cur_time, task, task_dst,
                                           calculate_penalty=self.use_penalty)
        state, next_task = self.get_state()
        if not self.use_penalty:
            penalty = 0
        reward = self._compute_reward(cur_time, penalty=penalty, last=last)
        return state, next_task, reward

    def step_split(self, action_values: list[int], task: Task, fractions: Optional[list[float]], last: bool = False):
        """
        action_values = destination nodes for task
        fractions = proportions to split task (one proportion for each node)
        """
        decision_delay = 50 # TODO move in different place
        penalty_cant_split = lambda: 1.0

        penalty_sum = 0
        cur_time = task.start_time
        self.perform_events(cur_time)
        if fractions is not None:
            cpu_parts = divide_int(task.cpu, fractions)
            size_parts = divide_int(task.size, fractions)
            LOG.debug(f"splitting task {task.task_id} into {fractions}: cpu {task.cpu} -> {cpu_parts}, size {task.size} -> {size_parts}")
            for action_value, cpu_part, size_part in zip(action_values, cpu_parts, size_parts):
                if cpu_part == 0:
                    continue
                task_dst = self.node_labels[action_value]
                # self.clean_task_exec_states(task_dst, cur_time)
                # cur_time += decision_delay
                task_alt = copy.deepcopy(task)
                task_alt.cpu = cpu_part
                task_alt.size = size_part
                constraints_met, penalty, _ = self.deploy_task(cur_time, task_alt, task_dst,
                                                               calculate_penalty=self.use_penalty)
                if self.use_penalty:
                    penalty_sum += penalty
        else:
            if self.use_penalty:
                penalty_sum += penalty_cant_split()
        state, next_task = self.get_state()
        if not self.use_penalty:
            penalty_sum = 0
        reward = self._compute_reward(cur_time, penalty=penalty_sum, last=last)
        return state, next_task, reward

    def prepare_scheduler_input(self, schedule_start_time: int, task_remainders: list[TaskExecution]) -> list[tuple[str, int, int, int]]:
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

    def calculate_transfer_time(self, task: Task, path_edges: PathEdges) -> tuple[Optional[int], int]:
        if path_edges is None:
            return None, 0
        if not path_edges:
            return 0, 0
        common_bandwidth = min(
            [int(self.G[i][j][m]['bandwidth']) - int(self.G[i][j][m]['current_bandwidth']) for i, j, m in path_edges])
        if common_bandwidth > 0:
            transfer_time = ceil(task.size / common_bandwidth)
        else:
            transfer_time = None
        return transfer_time, common_bandwidth

    def estimate_max_task_part(self, task: Task, task_dst: str, path_edges: PathEdges,
                               cur_time: int) -> float:
        fraction_numer = 1
        fraction_denom = 1
        max_fraction = 0.0
        for i in range(self.max_part_estimation_steps):
            fraction = fraction_numer / float(fraction_denom)
            task_part = get_task_fraction(task, fraction)
            arrival_time, _, finish_time, _, _, _ = self.schedule_transfer_and_execution(
                task_part, task_dst, path_edges, cur_time, calculate_penalty=False)
            if arrival_time is None:
                # no path
                return 0.0
            fraction_denom *= 2
            fraction_numer *= 2
            if finish_time is None:
                # not schedulable, try smaller fraction of task
                # LOG.debug(f"EST.: task {task.task_id} fraction {fraction}: FALSE")
                fraction_numer -= 1
            else:
                # schedulable, try bigger fraction of task
                # LOG.debug(f"EST.: task {task.task_id} fraction {fraction}: TRUE")
                if fraction > max_fraction:
                    max_fraction = fraction
                if fraction_denom == fraction_numer:
                    return 1.0
                fraction_numer += 1
        return max_fraction

    def schedule_transfer_and_execution(self, task: Task, task_dst: str, path_edges: PathEdges, cur_time: int,
                                        calculate_penalty: bool = True) \
            -> tuple[Optional[int], int, Optional[int],
                     Optional[dict[str, TaskExecution]], Optional[TasksSchedule], Optional[int]]:
        """
        returns: finish timestamp (of execution), arrival timestamp, common bandwidth,
                 task states (extended with new task), tasks schedule, penalty
        """
        penalty_non_schedulable = lambda: 2.0
        penalty_links_overload = lambda: 1.0
        penalty = 0 if calculate_penalty else None

        # calculating task arrival time on dst node
        transfer_time, common_bandwidth = self.calculate_transfer_time(task, path_edges)

        if transfer_time is None:
            # LOG.debug(f"CONSTRAINTS: path not found")
            if calculate_penalty:
                penalty += penalty_links_overload()
                arrival_time = cur_time
                arrival_time_return = None
            else:
                # no need to build task execution schedule
                return None, 0, None, None, None, None
        else:
            arrival_time = cur_time + transfer_time
            arrival_time_return = arrival_time

        if arrival_time > task.start_time + task.max_response:
            if not calculate_penalty:
                return arrival_time_return, common_bandwidth, None, None, None, None

        # constructing schedule
        node_tasks = self.tasks_exec[task_dst]
        node_tasks_extended = dict(node_tasks)
        node_tasks_extended[task.task_id] = TaskExecution(task, self.G.nodes[task_dst]['max_cpu'],
                                                          arrival_time=arrival_time)
        tasks_data = self.prepare_scheduler_input(cur_time, list(node_tasks_extended.values()))
        # LOG.debug(f"node_tasks_extended list: {node_tasks_extended.keys()}")
        # LOG.debug(f"node tasks_data: {tasks_data}")
        # for k, v in node_tasks_extended.items():
        #     LOG.debug(f"task {k} state:")
        #     LOG.debug(v.arrival_time, v.continue_time, v.node_cpu_ms, v.cpu_remained_at(cur_time))
        tasks_schedule, schedulable = make_schedule(cur_time, tasks_data, lazy=not calculate_penalty)
        # if schedulable or calculate_penalty:
        #     for k, v in tasks_schedule.items():
        #         LOG.debug(f"task {k} schedule: {v}")

        if not schedulable:
            # deadline missed if we schedule this task
            # LOG.debug(f"CONSTRAINTS: deadlines missed")
            if calculate_penalty:
                # finish_time = tasks_schedule[task.task_id][-1][-1]
                # time_left = task.start_time + task.max_response - finish_time
                penalty += penalty_non_schedulable()
            finish_time_return = None
        else:
            finish_time = tasks_schedule[task.task_id][-1][-1]
            finish_time_return = finish_time

        if arrival_time_return is None:
            finish_time_return = None

        return arrival_time_return, common_bandwidth, finish_time_return, node_tasks_extended, tasks_schedule, penalty

    def deploy_task(self, cur_time, task, task_dst: str, transfer_time=None, path=None,
                    calculate_penalty=True, deploy=True) -> tuple[bool, Optional[int], Optional[float]]:
        """
        Check if constraints for deploying task at node task_dst are met, and if true, deploy it.
        return: constraints_met (bool), penalty (non-negative integer), max_fraction (if task.splittable and deploy = False)
        Penalty measures how far it is from meeting constraints.

        If deploy = False, then deployment and isn't done.
        If calculate_penalty = False, then penalty isn't calculated, and constraints are checked until first violation.
        If task.splittable = False, max_fraction = None.
        If task.splittable = True and deploy = False, then maximum fraction of task that meets the constraints is
        returned as max_fraction.
        If task.splittable = True and deploy = True, then input task's cpu and size are interpreted as a fraction
        to be deployed, and max_fraction calculation isn't done.
        Maximum fraction is estimated from below in config->max_part_estimation_steps steps of binary search,
        with precision = 1/2^max_part_estimation_steps.
        """
        penalty_node_memory_overload = lambda x: x / 100.0

        LOG.debug(f"{'DEPLOYING' if deploy else 'CHECKING'} task {task.task_id} at t={task.start_time} (max_response={task.max_response}, "
              f"cpu={task.cpu}, memory={task.memory}, size={task.size}) "
              f"from SRC {task.start_node} to DST {task_dst}")
        LOG.debug(f"node {task_dst}: max_cpu = {self._global_graph.nodes[task_dst]['max_cpu']}, "
                  f"memory = {self._global_graph.nodes[task_dst]['memory']} / "
                  f"{self._global_graph.nodes[task_dst]['max_memory']}")

        penalty = 0. if calculate_penalty else None
        if task.splittable and not deploy:
            max_fraction = 0.0
        else:
            max_fraction = None

        # checking memory constraints
        memory_left = self.G.nodes[task_dst]['max_memory'] - (self.G.nodes[task_dst]['memory'] + task.memory)
        constraints_met = True
        if memory_left < 0:
            constraints_met = False
            # LOG.debug(f"CONSTRAINTS: can't execute task on {task_dst}, overload by memory {-memory_left}")
            if calculate_penalty:
                penalty += penalty_node_memory_overload(max(-memory_left, 0))

        if not constraints_met and not calculate_penalty:
            if deploy:
                LOG.debug(f"DROPPING task {task.task_id}")
            return constraints_met, None, max_fraction

        # finding path
        if task.start_node != task_dst:
            path_edges = self.find_path(task.start_node, task_dst)
        else:
            path_edges = []

        # scheduling transfer and execution intervals
        if not deploy and task.splittable:
            # scheduling transfer and execution intervals for different task fractions to find the max
            # fitting task fraction
            max_fraction = self.estimate_max_task_part(task, task_dst, path_edges, cur_time)
            if max_fraction < 1.0:
                constraints_met = False
        else:
            transfer_end_time, common_bandwidth, end_time, node_tasks_extended, tasks_schedule, penalty_inc = \
                self.schedule_transfer_and_execution(task, task_dst, path_edges, cur_time,
                                                     calculate_penalty=calculate_penalty)
            if transfer_end_time is None or end_time is None:
                constraints_met = False
            if calculate_penalty:
                penalty += penalty_inc
            # LOG.debug(f"task {task.task_id} full schedule: {task.start_time}, {transfer_end_time}, {end_time}, "
            #           f"{task.start_time} + {task.max_response}")

        if not constraints_met and not calculate_penalty:
            if deploy:
                LOG.debug(f"DROPPING task {task.task_id}")
            return constraints_met, None, max_fraction

        if not constraints_met and deploy:
            LOG.debug(f"DROPPING task {task.task_id}")

        if constraints_met and not task.splittable:
            max_fraction = 1.

        # reserving links and node resources for task
        if deploy and constraints_met:
            # reserving links to transfer task to task_dst
            for i, j, m in path_edges:
                self.reserve_link_bandwidth((i, j, m), common_bandwidth, transfer_end_time)
                LOG.debug(f"reserve link {(i, j, m)} by bw {common_bandwidth} until {transfer_end_time}")
            # reserving node resources for task execution
            LOG.debug(f"reserve node {task_dst} resources: "
                  f"memory ({self.G.nodes[task_dst]['memory']} + {task.memory}) / {self.G.nodes[task_dst]['max_memory']} "
                  f"for some time within [{transfer_end_time}, {end_time}]")
            self.remove_node_schedule(task_dst, cur_time)
            self.events.add(Event(cur_time, 'clear_node_resource', {'node': task_dst}))
            self.update_task_exec_states(task_dst, cur_time, node_tasks_extended)
            self.schedule_node_resources(task_dst, node_tasks_extended, tasks_schedule)

        if not calculate_penalty:
            penalty = None
        else:
            LOG.debug(f"total penalty = {penalty}")
        return constraints_met, penalty, max_fraction

    def update_task_exec_states(self, node: str, cur_time: int,
                                task_exec_states_extended: dict[str, TaskExecution]):
        node_tasks_exec = self.tasks_exec[node]
        for task_id, task_exec in task_exec_states_extended.items():
            if task_id not in node_tasks_exec:
                node_tasks_exec[task_id] = task_exec
            else:
                task_exec = node_tasks_exec[task_id]
            task_exec.pause_task(cur_time)

    def find_path(self, src, dst):
        self._get_path_metric()
        path_edges = []
        try:
            path = shortest_path(self.G, src, dst, weight="path_metric", method="dijkstra")
        except nx.NetworkXNoPath:
            return None
        for i, j in zip(path[:-1], path[1:]):
            edges = list(self.G[i][j].keys())
            m_min = min(edges, key=lambda m: self.G[i][j][m]['path_metric'])
            if m_min >= INF_NUM / 10.:
                # found path has infinite weight, which counts as path not found
                LOG.debug("found path has infinite weight, so finite weight path is not found")
                return None
            path_edges.append((i, j, m_min))
        return path_edges

    def perform_events(self, current_time):
        while len(self.events.events) > 0 and self.events.events[0].t <= current_time:
            event = self.events.events[0]
            if event.event_type == 'free_node_resource':
                self.free_node_resources(event.t, event.data['node'], event.data['cpu'], event.data['memory'])
                LOG.debug(f"EVENT t={event.t}: free_node_resources({event.data['node']}, {event.data['cpu']}, {event.data['memory']})")
            elif event.event_type == 'reserve_node_resource':
                self.reserve_node_resources(event.t, event.data['node'], event.data['cpu'], event.data['memory'])
                LOG.debug(f"EVENT t={event.t}: reserve_node_resources({event.data['node']}, {event.data['cpu']}, {event.data['memory']})")
            elif event.event_type == 'clear_node_resource':
                node = event.data['node']
                self.free_node_resources(event.t, node, self.G.nodes[node]['cpu'], self.G.nodes[node]['memory'])
            elif event.event_type == 'free_link':
                self.free_link_bandwidth(event.data['link'], event.data['bandwidth'])
                LOG.debug(f"EVENT t={event.t}: free link {event.data['link']} bandwidth {event.data['bandwidth']}")
            elif event.event_type == 'resume_task':
                self.tasks_exec[event.data['node']][event.data['task_id']].pause_task(event.t, event.t)
                LOG.debug(f"EVENT t={event.t}: resume task on {event.data['node']}, task {event.data['task_id']}")
            elif event.event_type == 'pause_task':
                self.tasks_exec[event.data['node']][event.data['task_id']].pause_task(event.t)
                LOG.debug(f"EVENT t={event.t}: pause task on {event.data['node']}, task {event.data['task_id']}")
            elif event.event_type == 'finish_task':
                LOG.debug(f"EVENT t={event.t}: finish task on {event.data['node']}, task {event.data['task_id']} (cpu_remained = "
                      f"{self.tasks_exec[event.data['node']][event.data['task_id']].cpu_remained_at(event.t)})")
                self.tasks_exec[event.data['node']].pop(event.data['task_id'])
            self.events.pop(0)
            # :
            # for node in self.nodes:
            #     node_data = self.G.nodes[node]
            #     LOG.debug(f"\tnode {node}:, rsrc {node_data['cpu']}, {node_data['memory']}")
            # for i, j, m, edge_data in self.G.edges(data=True, keys=True):
            #     LOG.debug(f"\tlink {(i, j, m)}: {edge_data['current_bandwidth']}")

    def reserve_link_bandwidth(self, link: tuple[str, str, int], bandwidth: int, end_time: int):
        i, j, m = link
        if self.G[i][j][m]['current_bandwidth'] + bandwidth > self.G[i][j][m]['bandwidth']:
            LOG.debug(f"link {link}: reserving too much bandwidth")
        self.G[i][j][m]['current_bandwidth'] += bandwidth
        self.events.add(Event(end_time, 'free_link', {'link': link, 'bandwidth': bandwidth}))

    def free_link_bandwidth(self, link: tuple[str, str, int], bandwidth: int):
        i, j, m = link
        if self.G[i][j][m]['current_bandwidth'] - bandwidth < 0.0:
            LOG.debug(f"link {link}: freeing too much bandwidth")
        self.G[i][j][m]['current_bandwidth'] -= bandwidth

    def reserve_node_resources(self, cur_time: int, node: str, cpu: int, memory: int):
        self.G.nodes[node]['cpu'] += cpu
        self.G.nodes[node]['memory'] += memory
        # LOG.debug(f"update history at t={cur_time}")
        self.res_hist.update_history(node, cur_time, {'cpu': cpu, 'memory': memory})
        # assert(self.G.nodes[node]['cpu'] <= self.G.nodes[node]['max_cpu'])
        assert(self.G.nodes[node]['memory'] <= self.G.nodes[node]['max_memory'])
        # if self.G.nodes[node]['memory'] > self.G.nodes[node]['max_memory']:
        #     LOG.debug(f"node {node}: memory overload")

    def free_node_resources(self, cur_time: int, node: str, cpu: int, memory: int):
        self.G.nodes[node]['cpu'] -= cpu
        self.G.nodes[node]['memory'] -= memory
        # LOG.debug(f"update history at t={cur_time}")
        self.res_hist.update_history(node, cur_time, {'cpu': cpu, 'memory': memory})
        if self.G.nodes[node]['cpu'] < 0:
            LOG.debug(f"node {node}: cpu free error")
        if self.G.nodes[node]['memory'] < 0:
            LOG.debug(f"node {node}: memory free error")

    def remove_node_schedule(self, node: str, cur_time: int):
        """
        remove all events for node with time >= cur_time
        """
        idx_to_remove = [i for i, event in enumerate(self.events.events) if event.data.get('node') == node and event.t >= cur_time]
        for i in sorted(idx_to_remove, reverse=True):
            # LOG.debug(f"removed event {self.events.events[i]}")
            self.events.pop(i)


    # asserting that conflicting events were deleted before
    def schedule_node_resources(self, node: str,
                               tasks_states: dict[str, TaskExecution],
                               tasks_schedule: TasksSchedule):
        cpu = self.G.nodes[node]['max_cpu']
        for task_id, task_schedule in tasks_schedule.items():
            task_state = tasks_states[task_id]
            task = task_state.task
            for i, (t1, t2) in enumerate(task_schedule):
                assert(t1 >= task_state.arrival_time)
                memory = task.memory
                self.events.add(Event(t1, 'resume_task', {'node': node, 'task_id': task.task_id}))
                self.events.add(Event(t1, 'reserve_node_resource', {'node': node, 'cpu': cpu, 'memory': memory}))
                self.events.add(Event(t2, 'free_node_resource', {'node': node, 'cpu': cpu, 'memory': memory}))
                if i != len(task_schedule) - 1:
                    self.events.add(Event(t2, 'pause_task', {'node': node, 'task_id': task.task_id}))
                                                             # 'until': task_schedule[i+1][0]}))
                else:
                    self.events.add(Event(t2, 'finish_task', {'node': node, 'task_id': task.task_id}))
                # LOG.debug(f"added event at t={t1}: +{cpu}, +{memory}")
                # LOG.debug(f"added event at t={t2}: -{cpu}, -{memory}")

    def get_state(self):
        self._get_link_traffic()
        self._get_node_resources()
        state_features = []
        if self.in_traffic_to_states:
            state_features.append([self.in_free_links[i] for i in self.nodes])
        if self.out_traffic_to_states:
            state_features.append([self.out_free_links[i] for i in self.nodes])
        if self.cpu_to_states:
            state_features.append([self.cpu_remained[i] for i in self.nodes])
        if self.memory_to_states:
            state_features.append([self.memory_remained[i] for i in self.nodes])
        if self.probs_to_states:
            state_features.append([self.p_in[i] for i in self.nodes])
            state_features.append([self.p_out[i] for i in self.nodes])
        state = np.fromiter(itertools.chain(*state_features), dtype=np.float32)
        assert(len(state) != 0)
        return state, next(self.task_iter)

    def compute_reward_measure(self, cur_time, measure=None, last=False):
        if measure is None:
            if self.reward_magnitude == 'link_traffic':
                measure = self.link_traffic
        if self.base_reward == 'mean_times_std':
            return np.mean(measure) * np.std(measure)
        elif self.base_reward == 'mean':
            return np.mean(measure)
        elif self.base_reward == 'std':
            return np.std(measure)
        elif self.base_reward == 'diff_min_max':
            return np.max(measure) - np.min(measure)
        elif self.base_reward == 'min_max':
            return np.max(measure)
        elif self.base_reward == 'phi':
            phi_value = self.phi(self.res_hist, 0, cur_time)
            self.phi_history.append(phi_value)
            return phi_value
        elif self.base_reward == 'fixed':
            phi_value = self.phi(self.res_hist, 0, cur_time)
            self.phi_history.append(phi_value)
            if phi_value == 0:
                return -0.1 if not last else -1
            return 0.1 if not last else 1

    def _compute_reward(self, cur_time, penalty, current_reward_measure=None, last=False):
        if current_reward_measure is None:
            current_reward_measure = self.compute_reward_measure(cur_time, last=last)
        if self.reward_computation == 'value':
            reward = -current_reward_measure
        elif self.reward_computation == 'change':
            reward = self.reward_measure - current_reward_measure
        elif self.reward_computation == 'change_with_bonus':
            bonus = 0
            if current_reward_measure < self.reward_measure:
                bonus = (0.1 - current_reward_measure) / (0.1 + current_reward_measure)
                bonus = 0 if bonus < 0 else bonus
            reward = self.reward_measure - current_reward_measure + bonus
        self.reward_measure = current_reward_measure
        reward -= penalty
        return reward

    def reset(self):
        LOG.debug("env reset")
        # if self.seed_init_weights is None:
        #     self._define_init_weights()
        self._reset_graph_attributes()
        self.events = Events()
        self.tasks_exec = defaultdict(dict)
        self.res_hist = ResourceHistory(self.G)
        # self.reward_measure = self.compute_reward_measure(0)
        self.reward_measure = 0
        self.task_iter = self.task_sequence()

    def end_episode(self):
        self.tracker.add_value('phi_values', self.phi_history)
        self.tracker.end_iteration()
        self.phi_history.clear()
