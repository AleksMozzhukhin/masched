import gin.tf
import os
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
from cfn_stand.data_structures import Task, InputData
from cfn_stand.config import MateActions
from cfn_stand.history import HistoryTracker
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.algorithm.mate.environment.event_manager import Event, Events
from cfn_stand.resource_history import ResourceHistory
from cfn_stand.algorithm.mate.environment.scheduler import make_schedule
from typing import Optional, Generator, Any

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
class TaskExecution(object):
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

    """
    Returns how many cpu ticks will be remained at time t (assuming no pauses occur since continue_time)
    """
    def cpu_remained_at(self, t: int) -> int:
        if self.continue_time is None or t <= self.continue_time:
            return self.cpu_remained
        elif t >= self.end_time:
            return 0
        else:
            return ceil((t - self.continue_time) * self.node_cpu_ms) # node_cpu is in ticks/ms

    """
    Update task data considering the task will pause at time_pause and continue at time_continue.
    """
    def pause_task(self, pause_time: int, continue_time: Optional[int] = None):
        self.cpu_remained = self.cpu_remained_at(pause_time)
        self.continue_time = continue_time
        if self.continue_time is None:
            self.end_time = None
        else:
            self.end_time = self.continue_time + ceil(self.cpu_remained / self.node_cpu_ms)



@gin.configurable
class Environment(object):
    def __init__(self,
                 resource_manager: ResourceManager,
                 current_topology,
                 action_config: MateActions, # not needed now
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
            assert(graph.nodes[i].get('max_cpu') is not None) # DEBUG
            assert(graph.nodes[i].get('max_memory') is not None) # DEBUG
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

    def check_constraints(self, action_type: str, action_value: int, task, step_back=False, last=False) -> int:
        """
        action_value = destination node for task
        return: penalty, > 0 if constraints were violated
        """
        decision_delay = 50 # TODO move in different place
        if action_type == 'deploy':
            task_dst = self.node_labels[action_value]
            cur_time = task.start_time
            self.perform_events(cur_time)
            # self.clean_task_exec_states(task_dst, cur_time)
            # cur_time += decision_delay # TODO if it's the same for all choices of dst_node and we won't use
            #                            # earlier time anymore, then perform events here
            penalty = self.deploy_task(cur_time, task, task_dst, step_back=step_back, virtual=True)
            return penalty

    def step(self, action_type: str, action_value: int, task, step_back=False, last=False):
        """
        action_value = destination node for task
        """
        decision_delay = 50 # TODO move in different place
        if action_type == 'deploy':
            task_dst = self.node_labels[action_value]
            cur_time = task.start_time
            self.perform_events(cur_time)
            # self.clean_task_exec_states(task_dst, cur_time)
            # cur_time += decision_delay
            penalty = self.deploy_task(cur_time, task, task_dst, step_back=step_back)
            state, next_task = self.get_state()
            if not self.use_penalty:
                penalty = 0
            reward = self._compute_reward(cur_time, penalty=penalty, last=last)
            return state, next_task, reward

    """
    task_remainders: task execution data for all tasks that were assigned to considered node (excluding some finished tasks)
    Task data is up-to-date for t = schedule_start_time (unless the time is specified in field description, like cpu_remained)
    Returns all remainders of tasks from task_remainders by moment schedule_start_time in format
    list[(task_id, arrival_timestamp, execution_duration, deadline_timestamp)]
    """
    def prepare_scheduler_input(self, schedule_start_time: int, task_remainders: list[TaskExecution]) -> list[tuple[str, int, int, int]]:
        tasks_data = []
        tasks_exec_time_remained = defaultdict(int)
        for task_execution in task_remainders:
            task = task_execution.task
            cpu_remained = task_execution.cpu_remained_at(schedule_start_time)
            execution_duration = ceil(cpu_remained / task_execution.node_cpu_ms)
            deadline_time = task.start_time + task.max_response
            tasks_data.append((task.task_id, task_execution.arrival_time, execution_duration, deadline_time))
        return tasks_data

    def deploy_task(self, cur_time, task, task_dst: str, step_back=False, virtual=False) -> int:
        penalty_deadline_miss = lambda x: x / 10000.0 # TODO better and/or configurable
        penalty_non_schedulable = lambda: 2.0
        penalty_node_memory_overload = lambda x: x / 100.0
        penalty_links_overload = lambda: 1.0
        # TODO implement step_back=True behavior if needed
        print(f"{'DEPLOYING' if not virtual else 'CHECKING'} task {task.task_id} at t={task.start_time} (deadline={task.max_response}, "
              f"rsrc {task.cpu} {task.memory}, size={task.size}, "
              f"from SRC {task.start_node} to DST {task_dst}")  # DEBUG
        penalty = 0.
        start_node: str = task.start_node
        transfer_end_time = cur_time
        print(f"node {task_dst}: {self.G.nodes[task_dst]['cpu']} / {self.G.nodes[task_dst]['max_cpu']}, "
              f"{self.G.nodes[task_dst]['memory']} / {self.G.nodes[task_dst]['max_memory']}")

        memory_left = self.G.nodes[task_dst]['max_memory'] - (self.G.nodes[task_dst]['memory'] + task.memory)
        drop_task = False
        if memory_left < 0:
            drop_task = True
            # can't execute task on task_dst
            print(f"CONSTRAINTS: can't execute task on {task_dst}, overload by memory {-memory_left}, "
                  f"penalty += "
                  f"{penalty_node_memory_overload(max(-memory_left, 0))}") # DEBUG
            penalty += penalty_node_memory_overload(max(-memory_left, 0))

        if start_node != task_dst:
            # reserving links to transfer task to task_dst
            path_edges = self.find_path(start_node, task_dst) # TODO change method
            found_path = False
            if path_edges:
                common_bandwidth = min(
                    [self.G[i][j][m]['bandwidth'] - self.G[i][j][m]['current_bandwidth'] for i, j, m in path_edges])
                if common_bandwidth > 0:
                    found_path = True
            if found_path:
                print(f"found path = {path_edges}") # DEBUG
                for i, j, m in path_edges:
                    transfer_end_time += ceil(task.size / common_bandwidth)
                    if not virtual and not drop_task:
                        self.reserve_link_bandwidth((i, j, m), transfer_end_time, common_bandwidth)
                        print(f"reserve link {(i, j, m)} by bw {common_bandwidth} until {transfer_end_time}") # DEBUG
            else:
                drop_task = True
                print(f"CONSTRAINTS: path not found, penalty += {penalty_links_overload()}")
                penalty += penalty_links_overload()
        node_tasks = self.tasks_exec[task_dst]
        node_tasks_extended = dict(node_tasks)
        node_tasks_extended[task.task_id] = TaskExecution(task, self.G.nodes[task_dst]['max_cpu'],
                                                          arrival_time=transfer_end_time)
        tasks_data = self.prepare_scheduler_input(cur_time, list(node_tasks_extended.values()))
        tasks_schedule, schedulable = make_schedule(cur_time, tasks_data)
        # print("node_tasks_extended list:", node_tasks_extended.keys()) # DEBUG
        # print("node tasks_data:", tasks_data) # DEBUG
        # for k, v in node_tasks_extended.items():
        #     print(f"task {k} state:") # DEBUG
        #     print(v.arrival_time, v.continue_time, v.node_cpu_ms, v.cpu_remained_at(cur_time)) # DEBUG
        for k, v in tasks_schedule.items():
            print(f"task {k} schedule: {v}") # DEBUG
        print("schedulable:", schedulable) # DEBUG
        end_time = tasks_schedule[task.task_id][-1][-1]
        time_left = task.start_time + task.max_response - end_time
        if not schedulable:
            # deadline missed if we schedule this task
            drop_task = True
            print(f"CONSTRAINTS: deadlines missed, penalty += {penalty_non_schedulable()}") # DEBUG
            penalty += penalty_non_schedulable()
        if not virtual and not drop_task:
            # reserving node resources for task execution
            print(f"reserve node {task_dst} resources: "
                  f"({self.G.nodes[task_dst]['cpu']} + {task.cpu}) / {self.G.nodes[task_dst]['max_cpu']}, "
                  f"({self.G.nodes[task_dst]['memory']} + {task.memory}) / {self.G.nodes[task_dst]['max_memory']} "
                  f"until {end_time}") # DEBUG
            self.remove_node_schedule(task_dst, cur_time)
            self.events.add(Event(cur_time, 'clear_node_resource', {'node': task_dst}))
            self.update_task_exec_states(task_dst, cur_time, node_tasks_extended)
            self.schedule_node_resources(task_dst, node_tasks_extended, tasks_schedule)
        print(f"total penalty = {penalty}") # DEBUG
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

    def find_path(self, src, dst):
        self._get_path_metric()
        # yet not processing the situation when the path doesn't exist, TODO
        path_edges = []
        try:
            path = shortest_path(self.G, src, dst, weight="path_metric", method="dijkstra")
        except nx.NetworkXNoPath:
            return path_edges
        for i, j in zip(path[:-1], path[1:]):
            edges = list(self.G[i][j].keys())
            m_min = min(edges, key=lambda m: self.G[i][j][m]['path_metric'])
            if m_min >= INF_NUM / 10.:
                # found path has infinite weight, which counts as path not found
                print("found path has infinite weight, so finite weight path is not found") # DEBUG
                return []
            path_edges.append((i, j, m_min))
        return path_edges

    def perform_events(self, current_time):
        while len(self.events.events) > 0 and self.events.events[0].t <= current_time:
            event = self.events.events[0]
            if event.event_type == 'free_node_resource':
                self.free_node_resources(event.t, event.data['node'], event.data['cpu'], event.data['memory'])
                print(f"free_node_resources({event.data['node']}, {event.data['cpu']}, {event.data['memory']})") # DEBUG
            elif event.event_type == 'reserve_node_resource':
                self.reserve_node_resources(event.t, event.data['node'], event.data['cpu'], event.data['memory'])
                print(f"reserve_node_resources({event.data['node']}, {event.data['cpu']}, {event.data['memory']})") # DEBUG
            elif event.event_type == 'clear_node_resource':
                node = event.data['node']
                self.free_node_resources(event.t, node, self.G.nodes[node]['cpu'], self.G.nodes[node]['memory'])
            elif event.event_type == 'free_link':
                self.free_link(event.data['link'])
                print(f"free link {event.data['link']}") # DEBUG
            elif event.event_type == 'resume_task':
                self.tasks_exec[event.data['node']][event.data['task_id']].pause_task(event.t, event.t)
                print(f"resume task {event.data['node']} -> {event.data['task_id']}") # DEBUG
            elif event.event_type == 'pause_task':
                self.tasks_exec[event.data['node']][event.data['task_id']].pause_task(event.t)
                print(f"pause task {event.data['node']} -> {event.data['task_id']}") # DEBUG
            elif event.event_type == 'finish_task':
                print(f"finish task {event.data['node']} -> {event.data['task_id']}, cpu_remained = "
                      f"{self.tasks_exec[event.data['node']][event.data['task_id']].cpu_remained_at(event.t)}") # DEBUG
                self.tasks_exec[event.data['node']].pop(event.data['task_id'])
            self.events.pop(0)
            # # DEBUG:
            # for node in self.nodes:
            #     node_data = self.G.nodes[node]
            #     print(f"\tnode {node}:, rsrc {node_data['cpu']}, {node_data['memory']}") # DEBUG
            # for i, j, m, edge_data in self.G.edges(data=True, keys=True):
            #     print(f"\tlink {(i, j, m)}: {edge_data['current_bandwidth']}") # DEBUG

    def reserve_link_bandwidth(self, link: tuple[str, str, int], bandwidth: int, end_time: int):
        i, j, m = link
        if self.G[i][j][m]['current_bandwidth'] + bandwidth > self.G[i][j][m]['bandwidth']:
            print(f"link {link}: reserving too much bandwidth") # DEBUG
        self.G[i][j][m]['current_bandwidth'] += bandwidth
        self.events.add(Event(end_time, 'free_link', {'link': link, 'bandwidth': bandwidth}))

    def free_link_bandwidth(self, link: tuple[str, str, int], bandwidth: int):
        i, j, m = link
        if self.G[i][j][m]['current_bandwidth'] - bandwidth < 0.0:
            print(f"link {link}: freeing too much bandwidth") # DEBUG
        self.G[i][j][m]['current_bandwidth'] -= bandwidth

    def reserve_node_resources(self, cur_time: int, node: str, cpu: int, memory: int):
        self.G.nodes[node]['cpu'] += cpu
        self.G.nodes[node]['memory'] += memory
        print(f"update history at t={cur_time}")
        self.res_hist.update_history(node, cur_time, {'cpu': cpu, 'memory': memory})
        assert(self.G.nodes[node]['cpu'] <= self.G.nodes[node]['max_cpu'])
        assert(self.G.nodes[node]['memory'] <= self.G.nodes[node]['max_memory'])
        # if self.G.nodes[node]['memory'] > self.G.nodes[node]['max_memory']:
        #     print(f"node {node}: memory overload") # DEBUG

    def free_node_resources(self, cur_time: int, node: str, cpu: int, memory: int):
        self.G.nodes[node]['cpu'] -= cpu
        self.G.nodes[node]['memory'] -= memory
        print(f"update history at t={cur_time}")
        self.res_hist.update_history(node, cur_time, {'cpu': cpu, 'memory': memory})
        if self.G.nodes[node]['cpu'] < 0:
            print(f"node {node}: cpu free error") # DEBUG
        if self.G.nodes[node]['memory'] < 0:
            print(f"node {node}: memory free error") # DEBUG

    """
    remove all events for node with time >= cur_time
    """
    def remove_node_schedule(self, node: str, cur_time: int):
        idx_to_remove = [i for i, event in enumerate(self.events.events) if event.data.get('node') == node and event.t >= cur_time]
        for i in sorted(idx_to_remove, reverse=True):
            # print(f"removed event {self.events.events[i]}") # DEBUG
            self.events.pop(i)

    # asserting that conflicting events were deleted before
    def schedule_node_resources(self, node: str,
                               tasks_states: dict[str, TaskExecution],
                               tasks_schedule: dict[str, list[tuple[int, int]]]):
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
                # print(f"added event at t={t1}: +{cpu}, +{memory}") # DEBUG
                # print(f"added event at t={t2}: -{cpu}, -{memory}") # DEBUG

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
        print("env reset")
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
