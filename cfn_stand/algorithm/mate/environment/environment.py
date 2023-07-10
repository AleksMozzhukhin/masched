import gin.tf
import os
import copy
import numpy as np
import networkx as nx
# from collections import deque
from collections import defaultdict
from networkx.algorithms.shortest_paths import shortest_path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import itertools
import sys
import bisect
from math import ceil
sys.path.append('./cfn_stand')

from cfn_stand.data_structures import Task, InputData
from cfn_stand.config import MateActions
from cfn_stand.history import HistoryTracker
from networkx.drawing.nx_agraph import write_dot
from typing import Optional, Iterable, Any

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

"""
Event manager.
"""
class Event:
    def __init__(self, t: int, event_type: str, data: dict[str, Any]):
        self.t = t
        self.event_type = event_type
        self.data = copy.deepcopy(data)

class Events:
    def __init__(self):
        self.events: list[Event] = []
        self._timestamps: list[int] = [] # needed due to bisect.insort not having "key" argument before Python 3.10

    def add(self, event: Event):
        pos = bisect.bisect(self._timestamps, event.t)
        self._timestamps.insert(pos, event.t)
        self.events.insert(pos, event)

    def pop(self, idx=0):
        # TODO, if only pop(0) is going to be used, then change the lists to deques
        event = self.events.pop(idx)
        self._timestamps.pop(idx)
        return event


@gin.configurable
class Environment(object):
    def __init__(self,
                 current_topology,
                 action_config: MateActions, # not needed now
                 phi_func,
                 env_type='Test',
                 # traffic_profile='gravity_1',
                 init_sample=0,
                 cpu_to_states=True,
                 memory_to_states=True,
                 in_traffic_to_states=True,
                 out_traffic_to_states=True,
                 probs_to_states=False,
                 reward_magnitude='link_traffic', # TODO change? or doesn't matter
                 base_reward='phi',
                 reward_computation='change',
                 base_dir='topologies',
                 graph_dir='cfn_stand/algorithm/mate/graphs',
                 base_data_dir='data_examples',
                 topology='test.gml',
                 current_tasks=[] # not used now
                 ):

        env_type = [env for env in env_type.split('+')]
        self.env_type = env_type
        # self.traffic_profile = traffic_profile
        self.topology = topology
        self.base_data_dir = base_data_dir

        self.num_sample = init_sample - 1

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
        self.base_dir = base_dir
        self.graph_dir = graph_dir
        self.current_topology = current_topology
        self.initialize_environment()

        self.tracker = HistoryTracker()
        self.phi_history = []
        self.phi = phi_func
        self.current_tasks = sorted(current_tasks, key=lambda task: task.start_time)

        # self.prev_edges = []

        # self.act_types = {}
        # if action_config.deploy.action:
        #     self.act_types['deploy'] = (1, 0) # doesn't mean anything yet

        self.events = Events()

    def set_current_tasks(self, current_tasks):
        self.current_tasks = sorted(current_tasks, key=lambda task: task.start_time)

    def generate_graph(self):
        G = copy.deepcopy(self.topology_object)
        self.n_nodes = G.number_of_nodes()
        self.n_links = G.number_of_edges()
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
        for i in G.nodes:
            G.nodes[i]['cpu'] = 0
            G.nodes[i]['memory'] = 0
            assert(G.nodes[i].get('max_cpu') is not None) # DEBUG
            assert(G.nodes[i].get('max_memory') is not None) # DEBUG
            self.node_labels[cur_node_idx] = i
            self.node_indices[i] = cur_node_idx
            cur_node_idx += 1
        for i, j, m in G.edges:
            G[i][j][m]['label'] = G[i][j][m]['id']
            G[i][j][m]['id'] = idx
            G[i][j][m]['link_traffic'] = 0.0
            # G[i][j][m]['increments'] = 1
            # G[i][j][m]['reductions'] = 1
            # G[i][j][m]['weight'] = copy.deepcopy(self.init_weights[idx])
            link_ids_dict[idx] = (i, j, m)
            idx += 1
        self.G = G
        incoming_nodes, outcoming_nodes = self._generate_node_adjacencies(G)
        self.G.add_node('graph_data', link_ids_dict=link_ids_dict, incoming_nodes=incoming_nodes,
                        outcoming_nodes=outcoming_nodes)
        self.nodes = [i for i in G.nodes if i != 'graph_data']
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
            traffic = edge_data['link_traffic']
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
        inf_num = 1e15
        # link_traffic == 0.0 => path_metric = 1.0
        # link_traffic == 1.0 => path_metric = inf_num
        for i, j, m, edge_data in self.G.edges(keys=True, data=True):
            self.G[i][j][m]['path_metric'] = 1 / (1 - edge_data['link_traffic'] * (1 - 1 / inf_num))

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

    def load_topology_object(self, current_topology=None):
        try:
            if current_topology:
                self.topology_object = current_topology
            else:
                nx_file = os.path.join(self.base_dir, self.topology)
                self.topology_object = nx.MultiDiGraph(nx.read_gml(nx_file, destringizer=int))

        except:
            print("Bad input of topology.gml")

    """
    action = destination node for task
    """
    def step(self, action_type: str, action_value: int, task, step_back=False, last=False):
        if action_type == 'deploy':
            task_dst = self.node_labels[action_value]
            cur_time = task.start_time
            self.perform_events(cur_time)
            penalty = self.deploy_task(cur_time, task, task_dst, step_back)
            state = self.get_state()
            reward = self._compute_reward(cur_time, penalty=penalty, last=last)
            return state, reward

    def deploy_task(self, cur_time, task, task_dst: str, step_back=False) -> int:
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
        cpu_left = self.G.nodes[task_dst]['max_cpu'] - (self.G.nodes[task_dst]['cpu'] + task.min_cpu)
        memory_left = self.G.nodes[task_dst]['max_memory'] - (self.G.nodes[task_dst]['memory'] + task.min_memory)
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
                for i, j, m in path_edges:
                    end_time += ceil(task.size / self.G[i][j][m]['bandwidth'])
                    if not drop_task:
                        self.reserve_link((i, j, m), end_time)
                        print(f"reserve link {(i, j, m)} until {end_time}") # DEBUG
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
                  f"({self.G.nodes[task_dst]['cpu']} + {task.min_cpu}) / {self.G.nodes[task_dst]['max_cpu']}, "
                  f"({self.G.nodes[task_dst]['memory']} + {task.min_memory}) / {self.G.nodes[task_dst]['max_memory']} "
                  f"until {end_time}")  # DEBUG
            self.reserve_node_resources(task_dst, task.min_cpu, task.min_memory, end_time)
        print(f"total penalty = {penalty}") # DEBUG
        return penalty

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
            path_edges.append((i, j, m_min))
        return path_edges

    def perform_events(self, current_time):
        while len(self.events.events) > 0 and self.events.events[0].t <= current_time:
            event = self.events.events[0]
            if event.event_type == 'free_node_resource':
                self.free_node_resources(event.data['node'], event.data['cpu'], event.data['memory'])
                print(f"free_node_resources({event.data['node']}, {event.data['cpu']}, {event.data['memory']})") # DEBUG
            elif event.event_type == 'free_link':
                self.free_link(event.data['link'])
                print(f"free link {event.data['link']}") # DEBUG
            self.events.pop(0)
            for node in self.nodes:
                node_data = self.G.nodes[node]
                print(f"\tnode {node}:, rsrc {node_data['cpu']}, {node_data['memory']}") # DEBUG
            for i, j, m, edge_data in self.G.edges(data=True, keys=True):
                print(f"\tlink {(i, j, m)}: {edge_data['link_traffic']}") # DEBUG

    def reserve_link(self, link: tuple[str, str, int], end_time: int):
        # i, j, m = self.G['graph_data']['link_ids_dict'][link_id]
        i, j, m = link
        if self.G[i][j][m]['link_traffic'] == 1.0:
            print(f"link {link}: reserving already reserved link") # DEBUG
        self.G[i][j][m]['link_traffic'] = 1.0
        self.events.add(Event(end_time, 'free_link', {'link': link}))

    def free_link(self, link: tuple[str, str, int]):
        # i, j, m = self.G.nodes()['graph_data']['link_ids_dict'][link_id]
        i, j, m = link
        if self.G[i][j][m]['link_traffic'] == 0.0:
            print(f"link {link}: freeing already free link") # DEBUG
        self.G[i][j][m]['link_traffic'] = 0.0

    def reserve_node_resources(self, node: str, cpu: int, memory: int, end_time: int):
        self.G.nodes[node]['cpu'] += cpu
        self.G.nodes[node]['memory'] += memory
        if self.G.nodes[node]['cpu'] > self.G.nodes[node]['max_cpu']:
            assert False, f"node {node}: max cpu violation" # DEBUG
        if self.G.nodes[node]['memory'] > self.G.nodes[node]['max_memory']:
            assert False, f"node {node}: max memory violation" # DEBUG
        self.events.add(Event(end_time, 'free_node_resource', {'node': node, 'cpu': cpu, 'memory': memory}))

    def free_node_resources(self, node: str, cpu: int, memory: int):
        self.G.nodes[node]['cpu'] -= cpu
        self.G.nodes[node]['memory'] -= memory
        if self.G.nodes[node]['cpu'] < 0:
            print(f"node {node}: cpu free error") # DEBUG
        if self.G.nodes[node]['memory'] < 0:
            print(f"node {node}: memory free error") # DEBUG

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
        return state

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
            phi_value = self.phi(self.G, cur_time)
            self.phi_history.append(phi_value)
            return phi_value
        elif self.base_reward == 'fixed':
            phi_value = self.phi(self.G, cur_time)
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

    def reset(self, cur_time, change_sample=False):
        if change_sample:
            self.next_sample()
        else:
            # if self.seed_init_weights is None:
            #     self._define_init_weights()
            self._reset_graph_attributes()
        self.reward_measure = self.compute_reward_measure(cur_time)

    def initialize_environment(self, num_sample=None):
        if num_sample is not None:
            self.num_sample = num_sample
        else:
            self.num_sample += 1
        self.network = self.env_type[0] # is it used???
        self.load_topology_object(self.current_topology)
        self.generate_graph()

    def next_sample(self):
        if len(self.env_type) > 1:
            self.initialize_environment()
        else:
            self.num_sample += 1
            self._reset_graph_attributes()

    def define_num_sample(self, num_sample):
        self.num_sample = num_sample - 1

    def end_iteration(self):
        self.tracker.add_value('phi_values', self.phi_history)
        self.tracker.end_iteration()
        self.phi_history.clear()
