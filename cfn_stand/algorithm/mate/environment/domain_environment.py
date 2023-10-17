import gin.tf
import copy
import numpy as np
import itertools
import sys
from math import floor, isinf
sys.path.append('./cfn_stand')

from cfn_stand.resource_manager import ResourceManager
from cfn_stand.data_structures import Task, GraphPathElement
from cfn_stand.history import HistoryTracker
from cfn_stand.utils import divide_int, fit_task_fractions
from typing import Generator, Optional

from logging import getLogger
LOG = getLogger(__name__)

Path = list[GraphPathElement]

@gin.configurable
class BaseDomainEnvironment(object):
    def __init__(self,
                 resource_manager: ResourceManager,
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
                 use_penalty=True,
                 max_time_diff=0,
                 penalty_to_reward=False,
                 phi_calculation_moment='task_finish',
                 phi_final_interval='last_deadline'
                 ):
        num_features = 2  # transfer time and execution finish time are mandatory
        self.cpu_to_states = cpu_to_states
        if self.cpu_to_states:
            num_features += 1
        self.memory_to_states = memory_to_states
        if self.memory_to_states:
            num_features += 1
        self.num_features = num_features
        self.hg_num_features = num_features + 1  # maximum fraction is mandatory

        self.base_reward = base_reward
        self.reward_computation = reward_computation

        # self.constraints = constraints
        self.use_penalty = use_penalty
        self.max_time_diff = max_time_diff
        self.penalty_to_reward = penalty_to_reward
        self.phi_calculation_moment = phi_calculation_moment
        self.phi_final_interval = phi_final_interval

        self._resource_manager = resource_manager
        self.tracker = HistoryTracker()
        self.phi_history = []
        self.reward_history = []
        self.previous_time = 0
        self.num_tasks_placed = 0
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

    def get_node_domain_id(self, node: str):
        return self._resource_manager.get_global_graph().nodes[node]['domain_id']

    def get_node_idx_in_domain(self, node: str, domain_id):
        # TODO if used in experiments, optimize
        for idx, node_2 in enumerate(self._resource_manager.domain_node_sequence(domain_id)):
            if node_2 == node:
                return idx
        return None

    def get_domain_idx(self, domain_id):
        # TODO if used in experiments, optimize
        for idx, domain_id_2 in enumerate(self._resource_manager.domain_sequence):
            if domain_id_2 == domain_id:
                return idx
        return None

    def weights_to_fractions(self, weights_numpy: np.ndarray, max_fractions_dict: dict[str, float]):
        min_fraction_thres = 0.05  # TODO configurable ?
        fractions = weights_numpy / weights_numpy.sum()
        fractions[fractions <= min_fraction_thres] = 0
        fractions = fractions / fractions.sum()

        # convert max_fractions_dict to list with same indices of domains
        # as in weights_numpy and self._resource_manager.domain_sequence
        max_fractions = []
        for action_value, domain_id in enumerate(self._resource_manager.domain_sequence):
            max_fractions.append(max_fractions_dict[domain_id])

        # change fractions so they are less or equal than max_fractions
        fractions = fit_task_fractions(fractions, max_fractions)
        return fractions

    def get_domain_graph(self, domain_id):
        graph = self._resource_manager.get_domain_graph(domain_id)
        return self.generate_graph(copy.deepcopy(graph))

    def get_hyper_graph(self):
        graph = self._resource_manager.get_hyper_graph()
        return self.generate_graph(copy.deepcopy(graph))

    def _state_from_data(self, in_free_links, out_free_links, cpu_remained, memory_remained, node_sequence):
        state_features = []
        if self.in_traffic_to_states and in_free_links:
            state_features.append([in_free_links[i] for i in node_sequence])
        if self.out_traffic_to_states and out_free_links:
            state_features.append([out_free_links[i] for i in node_sequence])
        if self.cpu_to_states and cpu_remained:
            state_features.append([cpu_remained[i] for i in node_sequence])
        if self.memory_to_states and memory_remained:
            state_features.append([memory_remained[i] for i in node_sequence])
        if self.probs_to_states:
            state_features.append([self.p_in[i] for i in node_sequence])
            state_features.append([self.p_out[i] for i in node_sequence])
        state = np.fromiter(itertools.chain(*state_features), dtype=np.float32)
        assert(len(state) != 0)
        return state

    def compute_reward_measure(self, cur_time, task_placed=False, last=False,
                               task_finish_time: int = None):
        if task_placed:
            self.num_tasks_placed += 1

        if self.base_reward == 'phi':
            if self.phi_calculation_moment == 'task_spawn':
                phi_timestamp = cur_time
                if (self.max_time_diff > 0) and (phi_timestamp > self.max_time_diff):
                    self.previous_time = phi_timestamp - self.max_time_diff
                else:
                    self.previous_time = 0
                phi_value = self.phi(self._resource_manager.resource_history, self._resource_manager.penalty_history,
                                     self.previous_time, phi_timestamp)
            elif self.phi_calculation_moment == 'task_finish':
                virtual_resource_history, last_timestamp = self._resource_manager.perform_events_virtually(cur_time)
                phi_timestamp = task_finish_time
                if (self.max_time_diff > 0) and (phi_timestamp > self.max_time_diff):
                    self.previous_time = phi_timestamp - self.max_time_diff
                else:
                    self.previous_time = 0
                phi_value = self.phi(virtual_resource_history, self._resource_manager.penalty_history,
                                     self.previous_time, phi_timestamp)
            elif self.phi_calculation_moment == 'cur_tasks_finish':
                virtual_resource_history, last_timestamp = self._resource_manager.perform_events_virtually(cur_time)
                phi_timestamp = last_timestamp
                if (self.max_time_diff > 0) and (phi_timestamp > self.max_time_diff):
                    self.previous_time = phi_timestamp - self.max_time_diff
                else:
                    self.previous_time = 0
                phi_value = self.phi(virtual_resource_history, self._resource_manager.penalty_history,
                                     self.previous_time, phi_timestamp)
            self.phi_history.append(phi_value)
            return phi_value
        elif self.base_reward == 'tasks':
            if not last:
                if task_placed:
                    return 0.0
                else:
                    return 0.5
            else:
                return -self.num_tasks_placed
                # last_time = self._resource_manager.get_last_event_time()
                # self._resource_manager.perform_events(last_time + 1)
                #
                # last_phi = self.phi(
                #     self._resource_manager.resource_history, self._resource_manager.penalty_history, 0, last_time)
                # return 10.0 / (last_phi + 1e-3)

    def _compute_reward(self, cur_time, current_reward_measure=None, last=False, task_placed=False,
                        task_finish_time: int = None):
        if current_reward_measure is None:
            current_reward_measure = self.compute_reward_measure(cur_time, task_placed=task_placed, last=last,
                                                                 task_finish_time=task_finish_time)
        if self.reward_computation == 'value':
            reward = -current_reward_measure
        elif self.reward_computation == 'change':
            reward = self.reward_measure - current_reward_measure
            if self.penalty_to_reward:
                penalty = self._resource_manager.penalty_history.penalty_sum(self.previous_time, cur_time)
                reward -= penalty
        elif self.reward_computation == 'change_with_bonus':
            bonus = 0
            if current_reward_measure < self.reward_measure:
                bonus = (0.1 - current_reward_measure) / (0.1 + current_reward_measure)
                bonus = 0 if bonus < 0 else bonus
            reward = self.reward_measure - current_reward_measure + bonus
        self.reward_history.append(reward)
        self.reward_measure = current_reward_measure
        return reward

    def reset(self):
        # LOG.debug("env reset")
        # if self.seed_init_weights is None:
        #     self._define_init_weights()
        self._resource_manager.reset_graph_attributes()
        # self.reward_measure = self.compute_reward_measure(0)
        self.reward_measure = 0
        self.task_iter = self.task_sequence()

    def _save_data(self):
        if self.phi_final_interval == 'last_finish':
            last_time = self._resource_manager.get_last_event_time()
        elif self.phi_final_interval == 'last_finish_or_spawn':
            last_time = max(self._resource_manager.get_last_event_time(), self._resource_manager.latest_task_spawn)
        elif self.phi_final_interval == 'last_deadline':
            last_time = self._resource_manager.latest_task_deadline
        self._resource_manager.perform_events(last_time + 1)
        last_phi = self.phi(
                self._resource_manager.resource_history, self._resource_manager.penalty_history, 0, last_time)
        print(f'last phi = {last_phi}')
        self.phi_history.append(last_phi)
        self.tracker.add_value('tasks_placed', [self.num_tasks_placed])
        self.tracker.add_value('phi_values', self.phi_history)
        self.tracker.add_value('rewards', self.reward_history)

    def end_episode(self):
        self._save_data()
        self.tracker.end_iteration()
        self.phi_history.clear()
        self.reward_history.clear()
        self.previous_time = 0
        self.num_tasks_placed = 0


@gin.configurable
class GNNDomainEnvironment(BaseDomainEnvironment):
    def step_hg(self, action_value: int, task, last=False):
        """
        action_value = destination node for task
        """
        domain_dst = self._resource_manager.hyper_node_sequence[action_value]
        domain_id = self._resource_manager.get_hyper_node_domain_id(domain_dst)
        cur_time = task.start_time
        self._resource_manager.perform_events(cur_time)
        d_state = self.get_domain_state(domain_id)
        return d_state, domain_id

    def step_domain(self, domain_id: str, action_value: int, task, last=False):
        """
        action_value = destination node for task
        """
        task_dst = self._resource_manager.domain_node_sequence(domain_id)[action_value]
        cur_time = task.start_time
        _, penalty, _, _, _ = self._resource_manager.deploy_task(cur_time, task, task_dst,
                                                           calculate_penalty=self.use_penalty)
        if not self.use_penalty:
            penalty = 0.
        hg_state, next_task = self.get_hg_state()
        reward = self._compute_reward(cur_time, last=last)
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


@gin.configurable
class IndependentDomainEnvironment(BaseDomainEnvironment):
    def __init__(self, *args, **kwargs):
        super(IndependentDomainEnvironment, self).__init__(*args, **kwargs)
        self.all_paths: dict[str, tuple[int, Path]] = {}
        self.all_end_times: dict[str, int] = {}
        self.chosen_node_history = []
        self.penalty_history = []

    def check_domain_candidate_constraints(self, task: Task, domain_index: int, chosen_nodes: dict[str, int]) -> bool:
        """
        domain_index = destination domain for task
        return: constraints_met (bool), penalty, max_fraction (if task.splittable), available bandwidth on path
        """
        domain_id = self._resource_manager.domain_sequence[domain_index]
        destination_node_id = chosen_nodes[domain_id]
        destination_node = self._resource_manager.domain_node_sequence(domain_id)[destination_node_id]
        _, path = self.all_paths[destination_node]
        cur_time = task.start_time
        schedulable, _, _, _, _ = self._resource_manager.deploy_task(
                cur_time, task, destination_node, path=path, calculate_penalty=False, deploy=False)
        return schedulable

    def check_node_candidate_constraints(self, task: Task, node_index: int, domain_id: str,
                                         bandwidth_fraction: float = 1.0, bandwidth_to_take: Optional[int] = None) \
            -> tuple[bool, Optional[float], Optional[float], Optional[int], Optional[int]]:
        """
        action_value = destination node for task
        return: constraints_met (bool), penalty, max_fraction (if task.splittable), available bandwidth on path
        """
        node = self._resource_manager.domain_node_sequence(domain_id)[node_index]
        transfer_time, path = self.all_paths[node]
        return self._resource_manager.deploy_task(task.start_time, task, node, path=path,
                                                  bandwidth_fraction=bandwidth_fraction,
                                                  bandwidth_to_take=bandwidth_to_take,
                                                  calculate_penalty=False, deploy=False)

    def step(self, action_value: int, chosen_nodes: dict[str, int], task: Task, last: bool = False):
        """
        action_value = destination domain for task
        """
        domain_id = self._resource_manager.domain_sequence[action_value]
        destination_node_id = chosen_nodes[domain_id]
        destination_node = self._resource_manager.domain_node_sequence(domain_id)[destination_node_id]
        _, path = self.all_paths[destination_node]
        cur_time = task.start_time
        task_placed, penalty, _, _, _ = self._resource_manager.deploy_task(cur_time, task, destination_node, path=path,
                                                                           calculate_penalty=self.use_penalty)
        if self.use_penalty:
            LOG.debug(f"total penalty = {penalty}")
            self.penalty_history.append(penalty)
        self.chosen_node_history.append(destination_node)

        reward = self._compute_reward(cur_time, last=last, task_placed=task_placed,
                                      task_finish_time=self.all_end_times[destination_node])
        task = self.get_next_task()
        return reward, task

    def step_split(self, action_values: list[int], chosen_nodes: dict[str, int], task: Task,
                   fractions: Optional[list[float]],
                   available_bandwidths: dict[str, int],
                   last: bool = False):
        """
        action_values = destination domains for task
        """
        penalty = 0.

        cur_time = task.start_time
        all_parts_end_time = 0
        if fractions is not None:
            cpu_parts = divide_int(task.cpu, fractions)
            size_parts = divide_int(task.size, fractions)
            LOG.debug(f"splitting task {task.task_id} into {fractions}: cpu {task.cpu} -> {cpu_parts}, "
                      f"size {task.size} -> {size_parts}")
            LOG.debug(f"available bandwidths = {available_bandwidths}")

            for action_value, cpu_part, size_part, fraction in zip(
                    action_values, cpu_parts, size_parts, fractions):
                if cpu_part == 0:
                    continue

                task_alt = copy.deepcopy(task)
                task_alt.cpu = cpu_part
                task_alt.size = size_part

                domain_id = self._resource_manager.domain_sequence[action_value]
                destination_node_id = chosen_nodes[domain_id]
                available_bandwidth = available_bandwidths[domain_id]
                # destination_node_id = chosen_nodes.get(domain_id)
                # if destination_node_id is None:
                #     assert(cpu_part == 0)  # DEBUG
                #     continue
                destination_node = self._resource_manager.domain_node_sequence(domain_id)[destination_node_id]
                _, path = self.all_paths[destination_node]
                if isinf(available_bandwidth):
                    bw_to_take = float('inf')
                else:
                    bw_to_take = floor(available_bandwidth * fraction)
                constraints_met, cur_penalty, _, _, end_time = self._resource_manager.deploy_task(
                    cur_time, task_alt, destination_node, path=path, bandwidth_to_take=bw_to_take,
                    calculate_penalty=self.use_penalty)
                if all_parts_end_time is not None:
                    if end_time is None or end_time > all_parts_end_time:
                        all_parts_end_time = end_time
                if self.use_penalty:
                    penalty += cur_penalty
                    if cur_penalty > 0.:
                        LOG.debug(f"! added cur_penalty={cur_penalty} for not deploying task {task.task_id} "
                                  f"fraction {cpu_part/task.cpu} on node {destination_node}")
            if self.use_penalty:
                assert(penalty == 0.)
        else:
            constraints_met = False
            if self.use_penalty:
                cur_penalty = self._resource_manager.penalty_cant_split()
                penalty += cur_penalty
                self._resource_manager.penalty_history.add_penalty(cur_time, cur_penalty)
                self.penalty_history.append(penalty)
                LOG.debug(f"total penalty = {penalty}")
        reward = self._compute_reward(cur_time, last=last, task_placed=constraints_met,
                                      task_finish_time=all_parts_end_time)
        task = self.get_next_task()
        return reward, task

    def get_hg_state(self, task: Task, chosen_nodes: dict[str, int], max_fractions: dict[str, float]):
        hg_state = [task.start_time, task.max_response, task.size, task.cpu, task.memory]
        for domain_id in self._resource_manager.domain_sequence:
            domain_graph = self._resource_manager.get_domain_graph(domain_id)
            chosen_node_index = chosen_nodes[domain_id]
            chosen_node = self._resource_manager.domain_node_sequence(domain_id)[chosen_node_index]
            node_data = domain_graph.nodes[chosen_node]
            transfer_time, _ = self.all_paths[chosen_node]
            if transfer_time is None:
                transfer_time = task.max_response + 1  # TODO something better?
            max_frac = max_fractions[domain_id]

            node_state = [
                    int(transfer_time),
                    int(self.all_end_times[chosen_node]),
                    int(max_frac * 1000)
            ]
            node_utilization = self._resource_manager.resource_history._time_average(
                    chosen_node, self.previous_time, task.start_time)
            if self.memory_to_states:
                # node_state.append(int(memory_fraction * 1000))
                node_state.append(int(node_utilization['memory'] / node_data['max_memory'] * 1000))
            if self.cpu_to_states:
                node_state.append(int(node_utilization['cpu'] / node_data['max_cpu'] * 1000))

            hg_state.extend(node_state)
        return np.fromiter(hg_state, dtype=np.int64)

    def get_next_task(self):
        task = next(self.task_iter)
        if task:
            self._resource_manager.perform_events(task.start_time)
            self._resource_manager.update_time_bounds(task)
            self.all_paths = self._resource_manager.calculate_all_transfer_times(task)
            self.all_end_times = self._resource_manager.calculate_all_end_times(task, self.all_paths)
        return task

    def get_domain_state(self, task: Task, domain_id: str):
        domain_state = [task.start_time, task.max_response, task.size, task.cpu, task.memory]
        domain_graph = self._resource_manager.get_domain_graph(domain_id)
        for node in self._resource_manager.domain_node_sequence(domain_id):
            node_data = domain_graph.nodes[node]
            transfer_time, _ = self.all_paths[node]
            if transfer_time is None:
                transfer_time = task.max_response + 1  # TODO something better?

            node_state = [
                    int(transfer_time),
                    int(self.all_end_times[node])
            ]
            node_utilization = self._resource_manager.resource_history._time_average(
                    node, self.previous_time, task.start_time)
            if self.memory_to_states:
                # node_state.append(int(memory_fraction * 1000))
                node_state.append(int(node_utilization['memory'] / node_data['max_memory'] * 1000))
            if self.cpu_to_states:
                node_state.append(int(node_utilization['cpu'] / node_data['max_cpu'] * 1000))

            domain_state.extend(node_state)

        return np.fromiter(domain_state, dtype=np.int64)

    def _save_data(self):
        super()._save_data()
        self.tracker.add_value('chosen_nodes', self.chosen_node_history)
        if self.use_penalty:
            if self.phi_final_interval == 'last_finish':
                last_time = self._resource_manager.get_last_event_time()
            elif self.phi_final_interval == 'last_finish_or_spawn':
                last_time = max(self._resource_manager.get_last_event_time(), self._resource_manager.latest_task_spawn)
            elif self.phi_final_interval == 'last_deadline':
                last_time = self._resource_manager.latest_task_deadline
            last_penalty = self._resource_manager.penalty_history.penalty_sum(0, last_time)
            print(f'last penalty = {last_penalty}')
            self.penalty_history.append(last_penalty)
            self.tracker.add_value('penalties', self.penalty_history)

    def end_episode(self):
        super().end_episode()
        self.chosen_node_history.clear()
        self.penalty_history.clear()
