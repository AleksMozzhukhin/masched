import gin.tf
import os
import copy
import numpy as np
import networkx as nx
# from collections import deque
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
from typing import Generator


@gin.configurable
class DomainEnvironment(object):
    def __init__(self,
                 resource_manager: ResourceManager,
                 action_config: MateActions,  # not needed now
                 phi_func,
                 cpu_to_states=True,
                 memory_to_states=True,
                 in_traffic_to_states=True,
                 out_traffic_to_states=True,
                 probs_to_states=False,
                 base_reward='phi',
                 reward_computation='change',
                 current_topology=None,  # unused, added for compatibility with normal Environment
                 constraints='zero_prob',  # TODO unused
                 use_penalty=False  # TODO unused
                 ):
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

        self.base_reward = base_reward
        self.reward_computation = reward_computation

        self._resource_manager = resource_manager
        self.tracker = HistoryTracker()
        self.phi_history = []
        self.phi = phi_func
        self.current_tasks: list[Task] = []
        self.task_iter = self.task_sequence()

    def task_sequence(self) -> Generator[Task, None, None]:
        for task in self.current_tasks:
            yield task
        yield None

    def set_current_tasks(self, current_tasks):
        self.current_tasks = sorted(current_tasks, key=lambda task: task.start_time)
        self.task_iter = self.task_sequence()

    def number_of_domains(self):
        return self._resource_manager.number_of_domains

    def get_number_of_nodes(self, domain_id):
        return self._resource_manager.get_number_of_nodes(domain_id)

    @property
    def domain_ids(self):
        return self._resource_manager.get_domain_ids()

    def generate_graph(self, graph):
        graph_name_to_index: dict[str, int] = {}
        cur_node_idx = 0
        for i in graph.nodes:
            graph.nodes[i]['cpu'] = 0
            graph.nodes[i]['memory'] = 0
            assert(graph.nodes[i].get('max_cpu') is not None) # DEBUG
            assert(graph.nodes[i].get('max_memory') is not None) # DEBUG
            graph_name_to_index[i] = cur_node_idx
            cur_node_idx += 1
        for i, j, m in graph.edges:
            graph[i][j][m]['link_traffic'] = 0.0
        incoming_nodes, outcoming_nodes = self._generate_node_adjacencies(graph, graph_name_to_index)
        graph.add_node('graph_data', incoming_nodes=incoming_nodes, outcoming_nodes=outcoming_nodes)
        return graph

    def _generate_node_adjacencies(self, graph, graph_name_to_index):
        # assuming G doesn't have a 'graph_data' node yet
        incoming_nodes = []
        outcoming_nodes = []
        for i in graph.nodes:
            for j in graph.neighbors(i):
                incoming_nodes.append(graph_name_to_index[i])
                outcoming_nodes.append(graph_name_to_index[j])
        return incoming_nodes, outcoming_nodes

    def get_domain_graph(self, domain_id):
        graph = self._resource_manager.get_domain_graph(domain_id)
        return self.generate_graph(copy.deepcopy(graph))

    def get_hyper_graph(self):
        graph = self._resource_manager.get_hyper_graph()
        return self.generate_graph(copy.deepcopy(graph))

    def step_hg(self, action_type: str, action_value: int, task, step_back=False, last=False):
        """
        action_value = destination node for task
        """
        if action_type == 'deploy':
            domain_dst = self._resource_manager.hyper_node_sequence[action_value]
            domain_id = self._resource_manager.get_hyper_node_domain_id(domain_dst)
            cur_time = task.start_time
            self._resource_manager.perform_events(cur_time)
            d_state = self.get_domain_state(domain_id)
            return d_state, domain_id

    def step_domain(self, domain_id: str, action_type: str, action_value: int, task, step_back=False, last=False):
        """
        action_value = destination node for task
        """
        if action_type == 'deploy':
            task_dst = self._resource_manager.domain_node_sequence(domain_id)[action_value]
            cur_time = task.start_time
            penalty = self._resource_manager.deploy_task(cur_time, task, task_dst, step_back)
            hg_state, next_task = self.get_hg_state()
            reward = self._compute_reward(cur_time, penalty=penalty, last=last)
            return hg_state, next_task, reward

    def get_hg_state(self):
        in_free_links, out_free_links = self._resource_manager.get_hyper_link_traffic()
        cpu_remained, memory_remained = self._resource_manager.get_hyper_node_resources()
        node_sequence = self._resource_manager.hyper_node_sequence
        return (self._state_from_data(in_free_links, out_free_links, cpu_remained, memory_remained, node_sequence),
                next(self.task_iter))

    def get_domain_state(self, domain_id):
        in_free_links, out_free_links = self._resource_manager.get_domain_link_traffic(domain_id)
        cpu_remained, memory_remained = self._resource_manager.get_domain_node_resources(domain_id)
        node_sequence = self._resource_manager.domain_node_sequence(domain_id)
        return self._state_from_data(in_free_links, out_free_links, cpu_remained, memory_remained, node_sequence)

    def _state_from_data(self, in_free_links, out_free_links, cpu_remained, memory_remained, node_sequence):
        state_features = []
        if self.in_traffic_to_states:
            state_features.append([in_free_links[i] for i in node_sequence])
        if self.out_traffic_to_states:
            state_features.append([out_free_links[i] for i in node_sequence])
        if self.cpu_to_states:
            state_features.append([cpu_remained[i] for i in node_sequence])
        if self.memory_to_states:
            state_features.append([memory_remained[i] for i in node_sequence])
        if self.probs_to_states:
            state_features.append([self.p_in[i] for i in node_sequence])
            state_features.append([self.p_out[i] for i in node_sequence])
        state = np.fromiter(itertools.chain(*state_features), dtype=np.float32)
        assert(len(state) != 0)
        return state

    def compute_reward_measure(self, cur_time, last=False):
        if self.base_reward == 'phi':
            phi_value = self.phi(self._resource_manager.resource_history, 0, cur_time)
            self.phi_history.append(phi_value)
            return phi_value
        elif self.base_reward == 'fixed':
            phi_value = self.phi(self._resource_manager.resource_history, 0, cur_time)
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
        self._resource_manager.reset_graph_attributes()
        # self.reward_measure = self.compute_reward_measure(0)
        self.reward_measure = 0
        self.task_iter = self.task_sequence()

    def end_episode(self):
        self.tracker.add_value('phi_values', self.phi_history)
        self.tracker.end_iteration()
        self.phi_history.clear()
