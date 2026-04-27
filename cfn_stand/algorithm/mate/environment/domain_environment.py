import logging
import os

import gin
import copy
import numpy as np
import itertools
import sys
from math import floor, isinf, sqrt

sys.path.append('./cfn_stand')

from cfn_stand.resource_manager import ResourceManager
from cfn_stand.data_structures import Task, GraphPathElement
from cfn_stand.history import HistoryTracker
from cfn_stand.utils import divide_int, fit_task_fractions, get_task_fraction
from typing import Generator, Optional

from logging import getLogger

LOG = getLogger(__name__)

Path = list[GraphPathElement]


class WelfordStateNormalizer:
    def __init__(self, size: int):
        self.size = size
        self.reset()

    def reset(self):
        self._state_num = 1
        self._state_mean = np.zeros(shape=self.size, dtype=np.float64)
        self._state_mean_diff = np.ones(shape=self.size, dtype=np.float64)

    def __call__(self, state):
        if self._state_num == 1:
            self._state_num += 1
            return state
        state_old = self._state_mean
        self._state_mean += (state - state_old) / self._state_num
        self._state_mean_diff += (state - state_old) * (state - state_old)
        self._state_num += 1
        return (state - self._state_mean) / np.sqrt(self._state_mean_diff / self._state_num)


@gin.configurable
class BaseDomainEnvironment(object):
    def __init__(self,
                 resource_manager: ResourceManager,
                 phi_func,
                 cpu_to_states=True,
                 memory_to_states=True,
                 cpu_deviation_to_states=False,
                 memory_deviation_to_states=False,
                 normalize_state=True,
                 in_traffic_to_states=True,
                 out_traffic_to_states=True,
                 probs_to_states=False,
                 base_reward='phi',
                 reward_computation='change',
                 current_topology=None,  # unused, added for compatibility with normal Environment
                 constraints='zero_prob',  # TODO unused
                 use_penalty=True,
                 penalty_type='if_placed',
                 penalty_scaling=1.0,
                 max_time_diff=0,
                 state_time_diff=0,
                 reward_time_diff=0,
                 penalty_to_phi=True,
                 penalty_to_reward=False,
                 phi_calculation_moment='task_finish',
                 phi_final_interval='last_deadline',
                 # THE REST ARE EXPERIMENTAL
                 task_cpu_scaling_coef=1000,
                 hg_greedy_heuristic='min_load',  # 'task_end' or 'min_load'
                 use_less_memory=False,
                 reset_normalizers_each_episode=False,
                 logging_enabled=True
                 ):
        self.logging_enabled = logging_enabled
        num_features = 0
        self.cpu_to_states = cpu_to_states
        if self.cpu_to_states:
            num_features += 1
        self.memory_to_states = memory_to_states
        if self.memory_to_states:
            num_features += 1
        self.memory_deviation_to_state = memory_deviation_to_states
        if self.memory_deviation_to_state:
            num_features += 1
        self.cpu_deviation_to_state = cpu_deviation_to_states
        if self.cpu_deviation_to_state:
            num_features += 1
        self.num_features = num_features
        self.hg_num_features = num_features + 1  # maximum fraction is mandatory
        self.normalize_state = normalize_state

        self.base_reward = base_reward
        self.reward_computation = reward_computation
        if self.base_reward == "phi_decrement" and self.reward_computation != "value":
            raise ValueError("""for reward='phi_decrement', reward_computation should be 'value'"""
                             """ (the value of 'phi_decrement' already contains phi change)""")

        # self.constraints = constraints
        self.use_penalty = use_penalty
        self.penalty_type = penalty_type
        self.penalty_scaling = penalty_scaling

        if self.penalty_type == "if_placed":
            self.penalty_verbose = False
        elif self.penalty_type == "constraints":
            self.penalty_verbose = True
        elif self.penalty_type == "constraints_verbose":
            self.penalty_verbose = True
        elif self.penalty_type == "constraints_verbose_v2":
            self.penalty_verbose = True
        elif self.penalty_type == "legacy":
            self.penalty_verbose = True
        # If penalty_verbose = False, checking constraints for placing task on a node is stopped after the first
        # constraint violation. Otherwise all constraints are checked (so, for example, even if task doesn't meet
        # node's memory constraints, we will know by how much time it would miss its deadline,
        # so we can calculate penalty based on all this information, if self.penalty_type suggests doing so).

        self.max_time_diff = max_time_diff
        self.state_time_diff = state_time_diff
        self.reward_time_diff = reward_time_diff
        self.penalty_to_phi = penalty_to_phi
        self.penalty_to_reward = penalty_to_reward
        self.phi_calculation_moment = phi_calculation_moment
        self.phi_final_interval = phi_final_interval

        self._resource_manager = resource_manager
        self.tracker = HistoryTracker()
        self.phi_history = []
        self.phi_components_history = [[] for i in range(4)]  # cpu load, memory load, cpu deviation, memory deviation
        self.reward_history = []
        self.state_previous_time = 0
        self.reward_previous_time = 0
        self.num_tasks_placed = 0
        self.phi = phi_func
        self.current_tasks: list[Task] = []
        self.task_iter = self.task_sequence()

        # EXPERIMENTAL
        # probabilities of actions seem to be more adequate if this is added
        # maybe because task.cpu is a very big number, while other numbers are usually smaller
        # value of 1000 seems to be good for dataset generated with task lengths set to [100;500] (uniformly chosen)
        self.task_cpu_scaling_coef = task_cpu_scaling_coef
        # which heuristic to use if choosing node candidate in a greedy way
        # task_end - chooses node which can finish task as early as possible
        #   good if minimizing total amount of used resources
        # min_load - chooses node which currently has minimum load
        #   good if minimizing deviation from average of used resources
        self.hg_greedy_heuristic = hg_greedy_heuristic
        # save less data about experiment
        # phi components, rewards, penalties and constraints are not saved if this is set to True
        #   (use it if experiment crashes because of insufficient memory)
        self.use_less_memory = use_less_memory

        self._greedy_phi = None
        self.current_task_number = -1
        self.reset_normalizers_each_episode = reset_normalizers_each_episode

    def get_episode_metrics(self):
        if self.phi_final_interval == 'last_finish':
            last_time = self._resource_manager.get_last_event_time()
        elif self.phi_final_interval == 'last_finish_or_spawn':
            last_time = max(self._resource_manager.get_last_event_time(), self._resource_manager.latest_task_spawn)
        elif self.phi_final_interval == 'last_deadline':
            last_time = self._resource_manager.latest_task_deadline
        else:
            last_time = 0

        self._resource_manager.perform_events(last_time + 1)

        last_phi, last_phi_vector = self.phi(
            self._resource_manager.resource_history,
            self._resource_manager.penalty_history,
            0, last_time,
            return_vector=True
        )

        last_penalty_unscaled = self._resource_manager.penalty_history.penalty_sum(0, last_time)

        # --- соберём истории (и ДОПИШЕМ финальные значения, как раньше делал _save_data) ---
        phi_hist = list(self.phi_history)
        phi_hist.append(float(last_phi))

        phi_comp = [list(x) for x in self.phi_components_history]
        for i in range(4):
            phi_comp[i].append(float(last_phi_vector[i]))

        rewards_hist = list(self.reward_history)

        # penalties per step (IndependentDomainEnvironment) + финальная сумма
        raw_pen_hist = list(getattr(self, "penalty_history", []))
        raw_pen_hist.append(float(last_penalty_unscaled))
        scaled_pen_hist = [float(x * self.penalty_scaling) for x in raw_pen_hist]

        chosen_nodes = list(getattr(self, "chosen_node_history", []))
        constraints = list(getattr(self, "constraints_history", []))

        failures = [
            int(getattr(self._resource_manager, "deadline_fail", 0)),
            int(getattr(self._resource_manager, "memory_fail", 0)),
            int(getattr(self._resource_manager, "transfer_fail", 0)),
        ]

        LOG.info(f"[process {os.getpid()}] episode metrics: "
                 f"phi={float(last_phi)}, penalty={float(last_penalty_unscaled)}, tasks_placed={self.num_tasks_placed}")

        return {
            "phi": float(last_phi),
            "phi_history": phi_hist,

            "phi_load_cpu": phi_comp[0],
            "phi_load_memory": phi_comp[1],
            "phi_deviation_cpu": phi_comp[2],
            "phi_deviation_memory": phi_comp[3],

            "rewards": rewards_hist,

            "penalties_unscaled": raw_pen_hist,
            "penalties": scaled_pen_hist,

            "tasks_placed": int(self.num_tasks_placed),
            "chosen_nodes": chosen_nodes,
            "constraints": constraints,

            "failures_deadline_mem_transfer": failures,
        }

    def set_greedy_phi(self, greedy_phi):
        self._greedy_phi = greedy_phi
        print(f'greedy_phi = {self._greedy_phi}')

    def __getstate__(self):
        # Исключаем генератор task_iter при сериализации (pickle)
        state = self.__dict__.copy()
        if 'task_iter' in state:
            del state['task_iter']
        return state

    def __setstate__(self, state):
        # Восстанавливаем состояние и заново создаем генератор
        self.__dict__.update(state)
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
            assert (graph.nodes[i].get('max_cpu') is not None)  # DEBUG
            assert (graph.nodes[i].get('max_memory') is not None)  # DEBUG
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
        # min_fraction_thres = 0.05
        fractions = weights_numpy / weights_numpy.sum()

        # # set random half of non-zero elements under threshold to zero,
        # # rescale fractions and repeat while there are such elements
        # if len(fractions) > 1:
        #     for i in range(int(np.log2(len(fractions))) + 1):
        #         fractions_under_thres = np.bitwise_and(fractions <= min_fraction_thres, fractions > 0)
        #         if not fractions_under_thres.any():
        #             break
        #         where = np.where(fractions_under_thres)[0]
        #         n_select = -(len(where) // -2)  # ceil(len(where) / 2)
        #         fractions[np.random.choice(where, n_select, replace=False)] = 0
        #         fractions = fractions / fractions.sum()
        #         # LOG.info(f"fractions updated: {fractions}")
        #     assert (not np.bitwise_and(fractions <= min_fraction_thres, fractions > 0).any())  # DEBUG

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
        return self.generate_graph(graph.copy())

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
        assert (len(state) != 0)
        return state

    def compute_reward_measure(self, cur_time, task_placed=False, last=False,
                               task_finish_time: int = None):
        # task_finish_time is not used now
        if task_placed:
            self.num_tasks_placed += 1

        if self.base_reward == 'phi_decrement':
            if self.phi_calculation_moment == 'task_finish':
                res_hist_extrapol_post_placing, all_cur_tasks_end_new = \
                    self._resource_manager.perform_events_virtually(cur_time)
                end_phi_calc_time = self.phi_max_time
                phi_pre_placing = self.phi(self.res_hist_extrapol_pre_placing, self._resource_manager.penalty_history,
                                           self.reward_previous_time, end_phi_calc_time)
                if self.use_penalty and self.penalty_to_phi and self._resource_manager.penalty_history._penalty_hist:
                    phi_pre_placing -= self._resource_manager.penalty_history._penalty_hist[-1][
                                           1] * self.penalty_scaling
                phi_post_placing, phi_vector_post_placing = self.phi(
                    res_hist_extrapol_post_placing, self._resource_manager.penalty_history,
                    self.reward_previous_time, end_phi_calc_time, return_vector=True)
            elif self.phi_calculation_moment == 'cur_tasks_finish':
                res_hist_extrapol_post_placing, all_cur_tasks_end_new = \
                    self._resource_manager.perform_events_virtually(cur_time)
                end_phi_calc_time = all_cur_tasks_end_new
                phi_pre_placing = self.phi(self.res_hist_extrapol_pre_placing, self._resource_manager.penalty_history,
                                           self.reward_previous_time, end_phi_calc_time)
                if self.use_penalty and self.penalty_to_phi and self._resource_manager.penalty_history._penalty_hist:
                    phi_pre_placing -= self._resource_manager.penalty_history._penalty_hist[-1][
                                           1] * self.penalty_scaling
                phi_post_placing, phi_vector_post_placing = self.phi(
                    res_hist_extrapol_post_placing, self._resource_manager.penalty_history,
                    self.reward_previous_time, end_phi_calc_time, return_vector=True)
            else:
                raise ValueError("invalid phi_calculation_moment value for reward=phi_decrement option")
            self.phi_history.append(phi_post_placing)
            for i in range(4):
                self.phi_components_history[i].append(phi_vector_post_placing[i])
            reward = phi_pre_placing - phi_post_placing
            LOG.debug(f"PHI CHANGED BY: {reward}")
            return -reward
        elif self.base_reward == 'phi':
            if self.phi_calculation_moment == 'task_spawn':
                phi_timestamp = cur_time
                phi_value, phi_vector = self.phi(self._resource_manager.resource_history,
                                                 self._resource_manager.penalty_history,
                                                 self.reward_previous_time, phi_timestamp, return_vector=True)
            elif self.phi_calculation_moment == 'task_finish':
                virtual_resource_history, last_timestamp = self._resource_manager.perform_events_virtually(cur_time)
                phi_timestamp = task_finish_time
                phi_value, phi_vector = self.phi(virtual_resource_history, self._resource_manager.penalty_history,
                                                 self.reward_previous_time, phi_timestamp, return_vector=True)
            elif self.phi_calculation_moment == 'cur_tasks_finish':
                virtual_resource_history, last_timestamp = self._resource_manager.perform_events_virtually(cur_time)
                phi_timestamp = last_timestamp
                phi_value, phi_vector = self.phi(virtual_resource_history, self._resource_manager.penalty_history,
                                                 self.reward_previous_time, phi_timestamp, return_vector=True)
            self.phi_history.append(phi_value)
            for i in range(4):
                self.phi_components_history[i].append(phi_vector[i])
            return phi_value
        elif self.base_reward == 'tasks':
            # if not last:
            res_hist_extrapol_post_placing, all_cur_tasks_end_new = \
                self._resource_manager.perform_events_virtually(cur_time)
            end_phi_calc_time = all_cur_tasks_end_new
            phi_post_placing, phi_vector_post_placing = self.phi(
                res_hist_extrapol_post_placing, self._resource_manager.penalty_history,
                self.reward_previous_time, end_phi_calc_time, return_vector=True)
            self.phi_history.append(phi_post_placing)
            for i in range(4):
                self.phi_components_history[i].append(phi_vector_post_placing[i])
            if task_placed:
                return -1.0 / len(self.current_tasks)
            else:
                return 50.0 / len(self.current_tasks)
            # else:
            #     return -self.num_tasks_placed
            # last_time = self._resource_manager.get_last_event_time()
            # self._resource_manager.perform_events(last_time + 1)
            #
            # last_phi = self.phi(
            #     self._resource_manager.resource_history, self._resource_manager.penalty_history, 0, last_time)
            # return 10.0 / (last_phi + 1e-3)
        elif self.base_reward == 'greedy_phi':
            res_hist_extrapol_post_placing, all_cur_tasks_end_new = \
                self._resource_manager.perform_events_virtually(cur_time)
            phi_post_placing, phi_vector_post_placing = self.phi(
                res_hist_extrapol_post_placing, self._resource_manager.penalty_history,
                self.reward_previous_time, all_cur_tasks_end_new, return_vector=True)
            self.phi_history.append(phi_post_placing)
            for i in range(4):
                self.phi_components_history[i].append(phi_vector_post_placing[i])
            current_greedy_phi = self._greedy_phi[self.current_task_number]
            if phi_post_placing > current_greedy_phi:
                return 0.1
            else:
                return -0.1
            # return phi_post_placing - current_greedy_phi

    def _compute_reward(self, cur_time, current_reward_measure=None, last=False, task_placed=False,
                        task_finish_time: int = None):
        if cur_time > self.reward_time_diff:
            self.reward_previous_time = cur_time - self.reward_time_diff
        else:
            self.reward_previous_time = 0

        if current_reward_measure is None:
            current_reward_measure = self.compute_reward_measure(cur_time, task_placed=task_placed, last=last,
                                                                 task_finish_time=task_finish_time)
        if self.reward_computation == 'value':
            reward = -current_reward_measure
        elif self.reward_computation == 'change':
            reward = self.reward_measure - current_reward_measure
            if self.penalty_to_reward:
                penalty = self._resource_manager.penalty_history.penalty_sum(self.reward_previous_time, cur_time)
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
        # Если в среде не было размещено задач (среда главного процесса), пропускаем логирование
        if self.num_tasks_placed == 0:
            return
        if self.phi_final_interval == 'last_finish':
            last_time = self._resource_manager.get_last_event_time()
        elif self.phi_final_interval == 'last_finish_or_spawn':
            last_time = max(self._resource_manager.get_last_event_time(), self._resource_manager.latest_task_spawn)
        elif self.phi_final_interval == 'last_deadline':
            last_time = self._resource_manager.latest_task_deadline
        self._resource_manager.perform_events(last_time + 1)
        last_phi, last_phi_vector = self.phi(
            self._resource_manager.resource_history, self._resource_manager.penalty_history, 0, last_time,
            return_vector=True)
        LOG.info(f'last phi = {last_phi:.4f}    (cpu load = {last_phi_vector[0]:.4f}, '
                 f'mem load = {last_phi_vector[1]:.6f}, cpu dev = {last_phi_vector[2]:.6f}, '
                 f'mem dev = {last_phi_vector[3]:.4f}, penalty (unscaled) = {last_phi_vector[4]:.4f})')
        LOG.info(f'tasks_placed = {self.num_tasks_placed}')
        self.phi_history.append(last_phi)
        for i in range(4):
            self.phi_components_history[i].append(last_phi_vector[i])
        self.tracker.add_value('tasks_placed', [self.num_tasks_placed])
        self.tracker.add_value('phi_values', self.phi_history)
        if not self.use_less_memory:
            self.tracker.add_value('phi_load_cpu', self.phi_components_history[0])
            self.tracker.add_value('phi_load_memory', self.phi_components_history[1])
            self.tracker.add_value('phi_deviation_cpu', self.phi_components_history[2])
            self.tracker.add_value('phi_deviation_memory', self.phi_components_history[3])
            self.tracker.add_value('rewards', self.reward_history)

    def disable_logging(self):
        self.logging_enabled = False

        # Отключаем трекер среды (если существует)
        if hasattr(self, 'tracker') and hasattr(self.tracker, 'disable'):
            self.tracker.disable()

        # Отключаем fail_tracker у ResourceManager (он пишет независимо от logging_enabled)
        if hasattr(self, '_resource_manager') and hasattr(self._resource_manager, 'fail_tracker'):
            ft = self._resource_manager.fail_tracker
            if hasattr(ft, 'disable'):
                ft.disable()

    def end_episode(self):
        # Save data only if this is the main environment (not a worker)
        if self.logging_enabled:
            self._save_data()
            self.tracker.end_iteration()

        # Always clear buffers to prevent state leakage between episodes
        self.phi_history.clear()
        for l in self.phi_components_history:
            l.clear()
        self.reward_history.clear()
        self.state_previous_time = 0
        self.reward_previous_time = 0
        self.num_tasks_placed = 0
        self.current_task_number = -1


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
        penalty = 0.  # not implemented because GNNDomainEnvironment is abandoned for now
        _, _, _, _, _ = self._resource_manager.deploy_task(cur_time, task, task_dst,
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
    # def __init__(self, *args, state_mode='sorted', **kwargs):
    def __init__(self, *args, state_mode='sequence', **kwargs):
        super(IndependentDomainEnvironment, self).__init__(*args, **kwargs)
        self.all_paths: dict[str, tuple[int, Path]] = {}
        self.all_end_times: dict[str, int] = {}
        self.chosen_node_history = []
        self.penalty_history = []
        self.state_mode = state_mode
        self.domain_state_to_sequence = {}
        self.hg_state_to_sequence = {}
        self._schedule_cache = None
        self._schedule_cache_key = None

        # integer indicating the reason why task failed to place:
        # 0 - task placed successfully
        # 1 - node memory overload
        # 2 - path not found
        # 3, -3 - task is not schedulable (-3 if task arrives at destination after the deadline)
        # 4 - task is splittable and not placed
        self.constraints_history = []

        hg_n_nodes = len([i for i in self._resource_manager.get_hyper_graph().nodes if i != 'graph_data'])
        self.domain_state_normalizers = {}
        self.hg_state_normalizer = WelfordStateNormalizer(4 + self.hg_num_features * hg_n_nodes)
        for domain_id, domain_graph in self._resource_manager._domain_graphs.items():
            n_nodes = len([i for i in domain_graph.nodes if i != 'graph_data'])
            self.domain_state_normalizers[domain_id] = WelfordStateNormalizer(4 + self.num_features * n_nodes)
        self._reset_prefilter_stats()

    def _reset_prefilter_stats(self):
        # Prefilter telemetry counters (per-episode)
        self._prefilter_calls = 0
        self._prefilter_skipped = 0
        self._prefilter_empty = 0
        self._prefilter_candidates = 0
        self._prefilter_masked = 0

    def get_prefilter_stats(self):
        return {
            "calls": int(getattr(self, "_prefilter_calls", 0)),
            "skipped": int(getattr(self, "_prefilter_skipped", 0)),
            "empty": int(getattr(self, "_prefilter_empty", 0)),
            "candidates": int(getattr(self, "_prefilter_candidates", 0)),
            "masked": int(getattr(self, "_prefilter_masked", 0)),
        }

    def choose_domain_candidate_greedy(self, chosen_nodes: dict[str, int]):
        if self.hg_greedy_heuristic == 'min_load':
            return self.choose_domain_candidate_greedy_min_load(chosen_nodes)
        elif self.hg_greedy_heuristic == 'task_end':
            return self.choose_domain_candidate_greedy_task_end_time(chosen_nodes)
        else:
            raise Exception('hg_greedy_heuristic must be "min_load" or "task_end"')

    def choose_domain_candidate_greedy_task_end_time(self, chosen_nodes: dict[str, int]):
        chosen_domain_index = None
        min_time = None
        for domain_id, node_index in chosen_nodes.items():
            if self.state_mode == 'sequence':
                destination_node = self._resource_manager.domain_node_sequence(domain_id)[node_index]
            else:
                destination_node = self._resource_manager.domain_node_sequence(domain_id)[
                    self.domain_state_to_sequence[domain_id][node_index]]
            end_time = self.all_end_times[destination_node]
            if chosen_domain_index is None or end_time < min_time:
                min_time = end_time
                chosen_domain_index = self._resource_manager.domain_sequence.index(domain_id)
        return chosen_domain_index

    def choose_domain_candidate_greedy_min_load(self, chosen_nodes: dict[str, int]):
        chosen_domain_index = None
        min_load = 0
        for domain_id, node_index in chosen_nodes.items():
            if self.state_mode == 'sequence':
                destination_node = self._resource_manager.domain_node_sequence(domain_id)[node_index]
            else:
                destination_node = self._resource_manager.domain_node_sequence(domain_id)[
                    self.domain_state_to_sequence[domain_id][node_index]]
            domain_graph = self._resource_manager.get_domain_graph(domain_id)
            node_data = domain_graph.nodes[destination_node]
            node_utilization = self.res_hist_extrapol_pre_placing._time_average(
                destination_node, self.state_previous_time, self.phi_max_time)

            load = (node_utilization['cpu'] / node_data['max_cpu']) + (
                    node_utilization['memory'] / node_data['max_memory'])
            if chosen_domain_index is None or load < min_load:
                min_load = load
                chosen_domain_index = self._resource_manager.domain_sequence.index(domain_id)
        return chosen_domain_index

    def check_domain_candidate_constraints(self, task: Task, domain_index: int, chosen_nodes: dict[str, int]) -> bool:
        """
        domain_index = destination domain for task
        return: constraints_met (bool), penalty, max_fraction (if task.splittable), available bandwidth on path
        """
        if self.state_mode == 'sequence':
            domain_id = self._resource_manager.domain_sequence[domain_index]
            destination_node_id = chosen_nodes[domain_id]
        else:
            domain_id = self._resource_manager.domain_sequence[self.hg_state_to_sequence[domain_index]]
            destination_node_id = self.domain_state_to_sequence[domain_id][chosen_nodes[domain_id]]
        destination_node = self._resource_manager.domain_node_sequence(domain_id)[destination_node_id]
        _, path = self.all_paths[destination_node]
        cur_time = task.start_time
        schedulable, _, _, _, _ = self._resource_manager._deploy_task_fast(
            cur_time, task, destination_node, path=path)
        return schedulable

    def check_node_candidate_constraints(self, task: Task, node_index: int, domain_id: str,
                                         bandwidth_fraction: float = 1.0, bandwidth_to_take: Optional[int] = None) \
            -> tuple[bool, dict, Optional[float], Optional[int], Optional[int]]:
        """
        action_value = destination node for task
        returns:
            constraints_met (bool),
            details on meeting constraints (brief),
            max_fraction (if task.splittable),
            available bandwidth on path
            task finish time
        """
        if self.state_mode == 'sequence':
            node = self._resource_manager.domain_node_sequence(domain_id)[node_index]
        else:
            node = self._resource_manager.domain_node_sequence(domain_id)[
                self.domain_state_to_sequence[domain_id][node_index]]
        transfer_time, path = self.all_paths[node]

        if (
                not getattr(task, "splittable", False)
                and bandwidth_fraction == 1.0
                and bandwidth_to_take is None
                and isinstance(self._schedule_cache, dict)
        ):
            task_key = self._resource_manager._make_task_cache_key(task)
            if task_key == self._schedule_cache_key:
                cached = self._schedule_cache.get(node)
                if cached is not None:
                    return self._check_node_candidate_cached(task, node, path, cached)

        return self._resource_manager._deploy_task_fast(task.start_time, task, node, path=path,
                                                        bandwidth_fraction=bandwidth_fraction,
                                                        bandwidth_to_take=bandwidth_to_take)

    def _check_node_candidate_cached(self, task: Task, node: str, path: Optional[Path], cached: dict):
        rm = self._resource_manager
        graph = rm.get_global_graph()
        avail_bw = rm.calculate_available_bandwidth(path)

        max_memory = graph.nodes[node]['max_memory']
        memory_left = max_memory - (graph.nodes[node]['memory'] + task.memory)
        constraints_details = {
            "placed": False,
            "memory_overload": max(0, -memory_left),
            "memory_overload_ratio": max(0, -memory_left) / max_memory,
        }
        if memory_left < 0:
            rm.memory_fail += 1
            return False, constraints_details, 0.0, avail_bw, None

        constraints = cached.get("constraints") or {}
        constraints_details.update(constraints)
        arrival_time = cached.get("arrival_time")
        end_time = cached.get("end_time")

        if constraints.get("path_not_found"):
            rm.transfer_fail += 1
        elif constraints.get("arrival_not_schedulable"):
            rm.transfer_fail += 1
        elif constraints.get("not_schedulable"):
            rm.deadline_fail += 1

        constraints_met = (arrival_time is not None) and (end_time is not None)
        return constraints_met, constraints_details, 0.0, avail_bw, end_time

    def calculate_penalty(self, task: Task, constraints_details: dict) -> float:
        penalty = None
        constr = constraints_details
        # LOG.debug(f"constraints details: {constr}")
        if self.penalty_type == 'if_placed':
            penalty_not_placed = lambda: 0.2

            penalty = (not constr['placed']) * penalty_not_placed()
        elif self.penalty_type == 'constraints_verbose':
            penalty_memory_overload = lambda x: x * 0.3
            penalty_path_unavailable = lambda: 0.2
            penalty_deadline_miss = lambda x: x * 0.3
            penalty_cant_split = lambda: 0.4

            if constr['placed']:
                penalty = 0.
            else:
                if not task.splittable:
                    penalty = (constr['memory_overload'] > 0) \
                              * penalty_memory_overload(constr['memory_overload_ratio']) + \
                              constr['path_not_found'] \
                              * penalty_path_unavailable() + \
                              constr['not_schedulable'] \
                              * penalty_deadline_miss(constr['deadline_miss'] / task.max_response)
                else:
                    penalty = penalty_cant_split()
        elif self.penalty_type == 'legacy':
            penalty_memory_overload = lambda x: x * 0.5
            penalty_path_unavailable = lambda: 0.2
            penalty_not_schedulable = lambda: 0.2
            penalty_cant_split = lambda: 0.2

            if constr['placed']:
                penalty = 0.
            else:
                # LOG.debug(f"constraints details: {constr}")
                if not task.splittable:
                    penalty = (constr['memory_overload'] > 0) \
                              * penalty_memory_overload(constr['memory_overload_ratio']) + \
                              constr['path_not_found'] \
                              * penalty_path_unavailable() + \
                              constr['not_schedulable'] \
                              * penalty_not_schedulable()
                else:
                    penalty = penalty_cant_split()
        elif self.penalty_type == 'constraints':
            penalty_memory_overload = lambda: 0.2
            penalty_path_unavailable = lambda: 0.2
            penalty_not_schedulable = lambda: 0.2
            penalty_cant_split = lambda: 0.4

            if constr['placed']:
                penalty = 0.
            else:
                # LOG.debug(f"constraints details: {constr}")
                if not task.splittable:
                    penalty = (constr['memory_overload'] > 0) \
                              * penalty_memory_overload() + \
                              constr['path_not_found'] \
                              * penalty_path_unavailable() + \
                              constr['not_schedulable'] \
                              * penalty_not_schedulable()
                else:
                    penalty = penalty_cant_split()
        elif self.penalty_type == 'constraints_verbose_v2':
            penalty_not_placed = lambda: 0.2 / 2
            penalty_memory_overload = lambda x: x * 0.3 / 2
            penalty_path_unavailable = lambda: 0.2 / 2
            penalty_deadline_miss = lambda x: x * 0.3 / 2
            penalty_cant_split = lambda: 0.4 / 2

            if constr['placed']:
                penalty = 0.
            else:
                if not task.splittable:
                    penalty = penalty_not_placed() + \
                              (constr['memory_overload'] > 0) \
                              * penalty_memory_overload(constr['memory_overload_ratio']) + \
                              constr['path_not_found'] \
                              * penalty_path_unavailable() + \
                              constr['not_schedulable'] \
                              * penalty_deadline_miss(constr['deadline_miss'] / task.max_response)
                else:
                    penalty = penalty_not_placed() + \
                              penalty_cant_split()
        return penalty

    def step(self, action_value: int, chosen_nodes: dict[str, int], task: Task, last: bool = False):
        """
        action_value = destination domain for task
        """
        if self.state_mode == 'sequence':
            domain_id = self._resource_manager.domain_sequence[action_value]
            destination_node_id = chosen_nodes[domain_id]
        else:
            domain_id = self._resource_manager.domain_sequence[self.hg_state_to_sequence[action_value]]
            destination_node_id = self.domain_state_to_sequence[domain_id][chosen_nodes[domain_id]]
        destination_node = self._resource_manager.domain_node_sequence(domain_id)[destination_node_id]
        _, path = self.all_paths[destination_node]
        cur_time = task.start_time
        task_placed, constraints_details, _, _, _ = self._resource_manager.deploy_task(
            cur_time, task, destination_node, path=path,
            calculate_penalty=(self.use_penalty and self.penalty_verbose))
        if self.use_penalty:
            penalty = self.calculate_penalty(task, constraints_details)
            LOG.debug(f"total penalty = {penalty}")
            self._resource_manager.penalty_history.add_penalty(cur_time, penalty)
            self.penalty_history.append(penalty)
        if constraints_details['placed']:
            constraints_brief = 0
        elif constraints_details['memory_overload'] > 0:
            constraints_brief = 1
        elif constraints_details['path_not_found']:
            constraints_brief = 2
        elif constraints_details['not_schedulable']:
            if constraints_details.get('arrival_not_schedulable', False):
                constraints_brief = -3
            else:
                constraints_brief = 3
        self.constraints_history.append(constraints_brief)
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
        if self.state_mode == 'sequence':
            new_chosen_nodes = chosen_nodes
        else:
            new_chosen_nodes = {domain: self.domain_state_to_sequence[domain][node] for domain, node in
                                chosen_nodes.items()}
        cur_time = task.start_time
        all_parts_end_time = 0
        constraints_details = {}
        constraints_details['slices'] = {}
        chosen_split = []
        if fractions is not None:
            cpu_parts = divide_int(task.cpu, fractions)
            size_parts = divide_int(task.size, fractions)
            LOG.debug(f"splitting task {task.task_id} into {fractions}: cpu {task.cpu} -> {cpu_parts}, "
                      f"size {task.size} -> {size_parts}")
            LOG.debug(f"available bandwidths = {available_bandwidths}")
            all_slices_placed = True
            for action_value, cpu_part, size_part, fraction in zip(
                    action_values, cpu_parts, size_parts, fractions):
                if cpu_part == 0:
                    continue

                task_alt = copy.deepcopy(task)
                task_alt.cpu = cpu_part
                task_alt.size = size_part

                domain_id = self._resource_manager.domain_sequence[action_value]
                destination_node_id = new_chosen_nodes[domain_id]
                available_bandwidth = available_bandwidths[domain_id]
                # destination_node_id = chosen_nodes.get(domain_id)
                # if destination_node_id is None:
                #     assert(cpu_part == 0)  # DEBUG
                #     continue
                destination_node = self._resource_manager.domain_node_sequence(domain_id)[destination_node_id]
                chosen_split.append((destination_node, fraction))
                _, path = self.all_paths[destination_node]
                if isinf(available_bandwidth):
                    bw_to_take = float('inf')
                else:
                    bw_to_take = floor(available_bandwidth * fraction)
                slice_constraints_met, slice_constraints_details, _, _, end_time = self._resource_manager.deploy_task(
                    cur_time, task_alt, destination_node, path=path, bandwidth_to_take=bw_to_take,
                    calculate_penalty=(self.use_penalty and self.penalty_verbose))
                all_slices_placed = all_slices_placed and slice_constraints_met
                if all_parts_end_time is not None:
                    if end_time is None or end_time > all_parts_end_time:
                        all_parts_end_time = end_time
                constraints_details['slices'][destination_node] = slice_constraints_details  # not used anywhere so far
                if not slice_constraints_met:
                    # algorithm works wrong, we must ensure all slices will be placed before placing any slices,
                    # or don't place any slices.
                    # but in MockPPOAgent it can happen if forced chosen nodes and fractions for task splitting
                    # can't be satisfied.
                    LOG.info(f"ERROR! didnt deploy task {task.task_id} "
                             f"fraction {cpu_part / task.cpu} on node {destination_node}")
            if not all_slices_placed:
                constraints_met = False
                LOG.info(f"ERROR! didnt deploy all slices of task {task.task_id}")
                LOG.info(f"constraints: {constraints_details}")
                chosen_nodes_list = [self._resource_manager.domain_node_sequence(
                    self._resource_manager.domain_sequence[action_value]
                )[new_chosen_nodes[self._resource_manager.domain_sequence[action_value]]]
                                     for action_value in action_values]
                chosen_nodes_fractions_ = {x: y for x, y in zip(chosen_nodes_list, fractions)}
                available_bandwidths_ = [available_bandwidths[self._resource_manager.domain_sequence[action_value]]
                                         for action_value in action_values]
                # available_bandwidths_dict2 = {x: y for x, y in zip(chosen_nodes_list, available_bandwidths_)}
                LOG.info(f"chosen nodes and fractions: {chosen_nodes_fractions_}")
                LOG.info(f"available bandwidths: {available_bandwidths_}")
            else:
                constraints_met = True
        else:
            constraints_met = False
        constraints_details['placed'] = constraints_met
        constraints_brief = 0 if constraints_met else 4
        # LOG.info(f"{task.task_id}: {constraints_details}")
        if self.use_penalty:
            penalty = self.calculate_penalty(task, constraints_details)
            LOG.debug(f"total penalty = {penalty}")
            self._resource_manager.penalty_history.add_penalty(cur_time, penalty)
            self.penalty_history.append(penalty)

        self.constraints_history.append(constraints_brief)
        chosen_split_str = " ".join((f"{node}:{round(frac, 6)}" for node, frac in chosen_split))
        self.chosen_node_history.append(chosen_split_str)
        reward = self._compute_reward(cur_time, last=last, task_placed=constraints_met,
                                      task_finish_time=all_parts_end_time)
        task = self.get_next_task()
        return reward, task

    def _calculate_resource_usage(self, resource_history, start_time, end_time):
        global_graph = self._resource_manager.get_global_graph()
        self.nodes_usage_sum = {'cpu': 0.0, 'memory': 0.0}
        self.nodes_timeavg_usages = {}
        for node in global_graph.nodes():
            rsrc_cap: dict[str, int] = resource_history.nodes_capacity[node]  # max_cpu and max_memory
            timeavg_rem = resource_history._time_average(node, start_time, end_time)
            timeavg_usage = dict(
                (rsrc, float(timeavg_rem[rsrc]) / rsrc_cap[rsrc]) for rsrc in ('cpu', 'memory')
            )
            self.nodes_timeavg_usages[node] = timeavg_usage
            for rsrc in ('cpu', 'memory'):
                self.nodes_usage_sum[rsrc] += timeavg_usage[rsrc]

    def _calculate_usage_deviation(self, node):
        global_graph = self._resource_manager.get_global_graph()
        deviation_cpu = pow(
            self.nodes_timeavg_usages[node]['cpu'] - self.nodes_usage_sum['cpu'] / global_graph.number_of_nodes(),
            2
        )
        deviation_memory = pow(
            self.nodes_timeavg_usages[node]['memory'] - self.nodes_usage_sum['memory'] / global_graph.number_of_nodes(),
            2
        )
        return deviation_cpu, deviation_memory

    def get_hg_state(self, task: Task, chosen_nodes: dict[str, int], max_fractions: dict[str, float]):
        if self.state_mode == 'sequence':
            return self._get_hg_state_sequence(task, chosen_nodes, max_fractions)
        else:
            return self._get_hg_state_sorted(task, chosen_nodes, max_fractions)
        # a = self._get_hg_state_sequence(task, chosen_nodes, max_fractions)
        # b = self._get_hg_state_sorted(task, chosen_nodes, max_fractions)
        # tf.print(f'sequence = {a}')
        # tf.print(f'sorted = {b}')
        # print(f'{self.hg_state_to_sequence}\n\n\n')
        # return b

    def _get_hg_state_sorted(self, task: Task, chosen_nodes: dict[str, int], max_fractions: dict[str, float]):
        hg_state = [task.max_response, task.size, int(task.cpu / self.task_cpu_scaling_coef), task.memory]
        node_util_and_index = []
        for seq_index, domain_id in enumerate(self._resource_manager.domain_sequence):
            domain_graph = self._resource_manager.get_domain_graph(domain_id)
            chosen_node_index = self.domain_state_to_sequence[domain_id][chosen_nodes[domain_id]]
            # print(f'Taking node {chosen_node_index} from index {chosen_nodes[domain_id]} for domain {domain_id}')
            chosen_node = self._resource_manager.domain_node_sequence(domain_id)[chosen_node_index]
            node_data = domain_graph.nodes[chosen_node]
            transfer_time, _ = self.all_paths[chosen_node]
            if transfer_time is None:
                transfer_time = task.max_response + 1  # TODO something better?
            max_frac = max_fractions[domain_id]

            c_used = sum(domain_graph.nodes[node]["cpu"] for node in domain_graph.nodes)
            C = sum(domain_graph.nodes[node]["max_cpu"] for node in domain_graph.nodes)
            s_used = sum(domain_graph.nodes[node]["memory"] for node in domain_graph.nodes)
            S = sum(domain_graph.nodes[node]["max_memory"] for node in domain_graph.nodes)
            domain_load = int((c_used / C) * 1000)

            node_utilization = self.res_hist_extrapol_pre_placing._time_average(
                chosen_node, self.state_previous_time, self.phi_max_time)
            if self.memory_deviation_to_state or self.cpu_deviation_to_state:
                deviation_cpu, deviation_memory = self._calculate_usage_deviation(chosen_node)
                node_util_and_index.append(
                    (seq_index, domain_load, node_utilization, node_data, deviation_cpu, deviation_memory))
            elif task.splittable:
                node_util_and_index.append((seq_index, int(max_frac * 1000), node_utilization, node_data, None, None))
            else:
                node_util_and_index.append((seq_index, domain_load, node_utilization, node_data, None, None))

        # node_util_and_index.sort(key=lambda x: x[2]['cpu'] / x[3]['max_cpu'])
        node_util_and_index.sort(key=lambda x: x[1])
        for state_index, elem in enumerate(node_util_and_index):
            seq_index, dom_info, node_utilization, node_data, deviation_cpu, deviation_memory = elem
            node_state = [dom_info]
            if self.memory_to_states:
                node_state.append(int(node_utilization['memory'] / node_data['max_memory'] * 1000))
            if self.cpu_to_states:
                node_state.append(int(node_utilization['cpu'] / node_data['max_cpu'] * 1000))
            if self.memory_deviation_to_state or self.cpu_deviation_to_state:
                if self.memory_deviation_to_state:
                    node_state.append(int(deviation_memory * 1000))
                if self.cpu_deviation_to_state:
                    node_state.append(int(deviation_cpu * 1000))

            self.hg_state_to_sequence[state_index] = seq_index
            hg_state.extend(node_state)

        if self.normalize_state:
            return self.hg_state_normalizer(np.fromiter(hg_state, dtype=np.int64))
        else:
            return np.fromiter(hg_state, dtype=np.int64)

    def _get_hg_state_sequence(self, task: Task, chosen_nodes: dict[str, int], max_fractions: dict[str, float]):
        hg_state = [task.max_response, task.size, int(task.cpu / self.task_cpu_scaling_coef), task.memory]
        for domain_id in self._resource_manager.domain_sequence:
            domain_graph = self._resource_manager.get_domain_graph(domain_id)
            chosen_node_index = chosen_nodes[domain_id]
            chosen_node = self._resource_manager.domain_node_sequence(domain_id)[chosen_node_index]
            node_data = domain_graph.nodes[chosen_node]
            transfer_time, _ = self.all_paths[chosen_node]
            if transfer_time is None:
                transfer_time = task.max_response + 1  # TODO something better?
            max_frac = max_fractions[domain_id]

            c_used = sum(domain_graph.nodes[node]["cpu"] for node in domain_graph.nodes)
            C = sum(domain_graph.nodes[node]["max_cpu"] for node in domain_graph.nodes)
            s_used = sum(domain_graph.nodes[node]["memory"] for node in domain_graph.nodes)
            S = sum(domain_graph.nodes[node]["max_memory"] for node in domain_graph.nodes)
            domain_load = int((c_used / C) * 1000)

            if task.splittable:
                node_state = [int(max_frac * 1000)]
            else:
                node_state = [domain_load]
            node_utilization = self.res_hist_extrapol_pre_placing._time_average(
                chosen_node, self.state_previous_time, self.phi_max_time)
            if self.memory_to_states:
                node_state.append(int(node_utilization['memory'] / node_data['max_memory'] * 1000))
            if self.cpu_to_states:
                node_state.append(int(node_utilization['cpu'] / node_data['max_cpu'] * 1000))
            if self.memory_deviation_to_state or self.cpu_deviation_to_state:
                deviation_cpu, deviation_memory = self._calculate_usage_deviation(chosen_node)
                if self.memory_deviation_to_state:
                    node_state.append(int(deviation_memory * 1000))
                if self.cpu_deviation_to_state:
                    node_state.append(int(deviation_cpu * 1000))

            hg_state.extend(node_state)
        if self.normalize_state:
            return self.hg_state_normalizer(np.fromiter(hg_state, dtype=np.int64))
        else:
            return np.fromiter(hg_state, dtype=np.int64)

    def get_next_task(self):
        # print('-------------------')
        task = next(self.task_iter)
        self.domain_state_to_sequence = {}
        self.hg_state_to_sequence = {}
        self.current_task_number += 1
        if task:
            self._resource_manager.perform_events(task.start_time)
            self._resource_manager.update_time_bounds(task)
            self.all_paths = self._resource_manager.calculate_all_transfer_times(task)
            self.all_end_times = self._resource_manager.calculate_all_end_times(task, self.all_paths)
            self._schedule_cache = self._resource_manager.get_schedule_cache(task)
            if self._schedule_cache is not None:
                self._schedule_cache_key = self._resource_manager._make_task_cache_key(task)
            else:
                self._schedule_cache_key = None

            cur_time = task.start_time
            if cur_time > self.state_time_diff:
                self.state_previous_time = cur_time - self.state_time_diff
            else:
                self.state_previous_time = 0

            # resource history extrapolation as if new tasks wouldn't spawn and current task wouldn't be placed
            self.res_hist_extrapol_pre_placing, self.all_cur_tasks_end = \
                self._resource_manager.perform_events_virtually(cur_time)

            # self.phi_max_time = self.all_cur_tasks_end
            self.phi_max_time = max(self.all_end_times.values())  # TODO which is better?
            # TODO maybe calculation which is based on max task finish time should be different for domain and hg
            #  (calculate it only for domain nodes (for domain) or node candidates (for hg))

            if self.cpu_deviation_to_state or self.memory_deviation_to_state:
                self._calculate_resource_usage(self.res_hist_extrapol_pre_placing, self.state_previous_time,
                                               self.phi_max_time)
        return task

    def get_domain_state(self, task: Task, domain_id: str):
        if self.state_mode == 'sequence':
            return self._get_domain_state_sequence(task, domain_id)
        else:
            return self._get_domain_state_sorted(task, domain_id)
        # a = self._get_domain_state_sequence(task, domain_id)
        # b = self._get_domain_state_sorted(task, domain_id)
        # tf.print(f'sequence = {a}', summarize=-1)
        # tf.print(f'sorted = {b}', summarize=-1)
        # print(f'{self.domain_state_to_sequence}\n\n\n')
        # return b

    def get_domain_states(self, task: Task):
        """Return domain states for all domains in a fixed order (self.domain_ids)."""
        return [self.get_domain_state(task, domain_id) for domain_id in self.domain_ids]

    def _get_domain_state_sorted(self, task: Task, domain_id: str):
        domain_state = [task.max_response, task.size, int(task.cpu / self.task_cpu_scaling_coef), task.memory]
        domain_graph = self._resource_manager.get_domain_graph(domain_id)
        state_to_sequence = {}
        node_util_and_index = []
        for seq_index, node in enumerate(self._resource_manager.domain_node_sequence(domain_id)):
            node_data = domain_graph.nodes[node]
            transfer_time, _ = self.all_paths[node]
            if transfer_time is None:
                transfer_time = task.max_response + 1  # TODO something better?

            node_utilization = self.res_hist_extrapol_pre_placing._time_average(
                node, self.state_previous_time, self.phi_max_time)
            if self.memory_deviation_to_state or self.cpu_deviation_to_state:
                deviation_cpu, deviation_memory = self._calculate_usage_deviation(node)
                node_util_and_index.append((seq_index, node_utilization, node_data, deviation_cpu, deviation_memory))
            else:
                node_util_and_index.append((seq_index, node_utilization, node_data, None, None))

        node_util_and_index.sort(key=lambda x: x[1]['cpu'] / x[2]['max_cpu'])
        for state_index, elem in enumerate(node_util_and_index):
            seq_index, node_utilization, node_data, deviation_cpu, deviation_memory = elem
            node_state = []
            if self.memory_to_states:
                # node_state.append(int(memory_fraction * 1000))
                node_state.append(int(node_utilization['memory'] / node_data['max_memory'] * 1000))
            if self.cpu_to_states:
                node_state.append(int(node_utilization['cpu'] / node_data['max_cpu'] * 1000))
            if self.memory_deviation_to_state or self.cpu_deviation_to_state:
                if self.memory_deviation_to_state:
                    node_state.append(int(deviation_memory * 1000))
                if self.cpu_deviation_to_state:
                    node_state.append(int(deviation_cpu * 1000))
            state_to_sequence[state_index] = seq_index

            domain_state.extend(node_state)

        self.domain_state_to_sequence[domain_id] = state_to_sequence
        if self.normalize_state:
            return self.domain_state_normalizers[domain_id](np.fromiter(domain_state, dtype=np.int64))
        else:
            return np.fromiter(domain_state, dtype=np.int64)

    def _get_domain_state_sequence(self, task: Task, domain_id: str):
        domain_state = [task.max_response, task.size, int(task.cpu / self.task_cpu_scaling_coef), task.memory]
        domain_graph = self._resource_manager.get_domain_graph(domain_id)
        for node in self._resource_manager.domain_node_sequence(domain_id):
            node_data = domain_graph.nodes[node]
            transfer_time, _ = self.all_paths[node]
            if transfer_time is None:
                transfer_time = task.max_response + 1  # TODO something better?

            node_state = []
            node_utilization = self.res_hist_extrapol_pre_placing._time_average(
                node, self.state_previous_time, self.phi_max_time)
            if self.memory_to_states:
                # node_state.append(int(memory_fraction * 1000))
                node_state.append(int(node_utilization['memory'] / node_data['max_memory'] * 1000))
            if self.cpu_to_states:
                node_state.append(int(node_utilization['cpu'] / node_data['max_cpu'] * 1000))
            if self.memory_deviation_to_state or self.cpu_deviation_to_state:
                deviation_cpu, deviation_memory = self._calculate_usage_deviation(node)
                if self.memory_deviation_to_state:
                    node_state.append(int(deviation_memory * 1000))
                if self.cpu_deviation_to_state:
                    node_state.append(int(deviation_cpu * 1000))

            domain_state.extend(node_state)

        if self.normalize_state:
            return self.domain_state_normalizers[domain_id](np.fromiter(domain_state, dtype=np.int64))
        else:
            return np.fromiter(domain_state, dtype=np.int64)

    def _save_data(self):
        super()._save_data()
        self.tracker.add_value('chosen_nodes', self.chosen_node_history)
        if not self.use_less_memory:
            self.tracker.add_value('constraints', self.constraints_history)

        if self.use_penalty:
            if self.phi_final_interval == 'last_finish':
                last_time = self._resource_manager.get_last_event_time()
            elif self.phi_final_interval == 'last_finish_or_spawn':
                last_time = max(self._resource_manager.get_last_event_time(), self._resource_manager.latest_task_spawn)
            elif self.phi_final_interval == 'last_deadline':
                last_time = self._resource_manager.latest_task_deadline
            last_penalty = self._resource_manager.penalty_history.penalty_sum(0, last_time)
            LOG.info(f'last penalty = {last_penalty * self.penalty_scaling:.4f}')
            self.penalty_history.append(last_penalty)
            if not self.use_less_memory:
                self.tracker.add_value('penalties_unscaled', self.penalty_history)
                self.tracker.add_value('penalties', [x * self.penalty_scaling for x in self.penalty_history])

    def end_episode(self):
        super().end_episode()
        self.chosen_node_history.clear()
        self.penalty_history.clear()
        self.constraints_history.clear()

    def reset(self):
        super().reset()
        if self.normalize_state and self.reset_normalizers_each_episode:
            self.hg_state_normalizer.reset()
            for d_norm in self.domain_state_normalizers.values():
                d_norm.reset()
        self._reset_prefilter_stats()
        self._schedule_cache = None
        self._schedule_cache_key = None

    # === НОВЫЕ МЕТОДЫ ДЛЯ ПОДДЕРЖКИ ВЕКТОРИЗАЦИИ ===

    def _softmax(self, x):
        """Вычисляет softmax для входного массива x."""
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()

    def _choose_action_numpy(self, logits, eps):
        """NumPy версия epsilon-greedy выбора действия из логитов.

        log_prob соответствует поведенческой политике
        (1-eps) * one_hot(argmax) + eps * Categorical(probs),
        чтобы совпадать с _behavior_log_prob в PPO update.
        """
        # Очистка логитов (NaN -> -inf и т.д.), аналогично версии на PyTorch
        logits = np.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)

        probs = self._softmax(logits)

        if np.random.uniform(0, 1) > eps:
            action = int(np.argmax(probs))
        else:
            action = int(np.random.choice(len(probs), p=probs))

        log_prob = self._behavior_log_prob_numpy(probs, action, eps)
        return action, log_prob, probs

    @staticmethod
    def _behavior_log_prob_numpy(probs: np.ndarray, action: int, eps: float) -> float:
        """Лог-вероятность поведенческой эпсилон-жадной политики на NumPy.

        Должно совпадать с BaseDomainPPOAgent._behavior_log_prob,
        чтобы old log_prob (rollout) и new log_prob (PPO update)
        относились к одному распределению.
        """
        greedy_idx = int(np.argmax(probs))
        action_prob = float(probs[int(action)])
        greedy_prob = float(probs[greedy_idx])
        if int(action) == greedy_idx:
            behavior_prob = (1.0 - float(eps)) + float(eps) * greedy_prob
        else:
            behavior_prob = float(eps) * action_prob
        return float(np.log(behavior_prob + 1e-8))

    def select_valid_nodes(self, task: Task, logits_by_domain, eps: float):
        """
        Batch version of select_valid_node for all domains in a fixed order (self.domain_ids).
        logits_by_domain must be a sequence aligned with self.domain_ids.
        """
        if logits_by_domain is None:
            raise ValueError("logits_by_domain is None")
        if len(logits_by_domain) != len(self.domain_ids):
            raise ValueError(
                f"logits_by_domain size mismatch: {len(logits_by_domain)} vs domains {len(self.domain_ids)}"
            )
        results = []
        for domain_id, logits in zip(self.domain_ids, logits_by_domain):
            results.append(self.select_valid_node(task, logits, domain_id, eps, return_mask=True))
        return results

    def _prefilter_candidate_mask(self, task: Task, domain_id: str, n_logits: int):
        """
        Быстрый (без deploy_task) фильтр очевидно невозможных узлов:
        - нет пути (all_paths[node] отсутствует или transfer_time=None)
        - нехватка памяти (max_memory - (used_memory + task.memory) < 0)
        Возвращает маску длины n_logits или None, если фильтрация невозможна.
        """
        if not self.all_paths:
            return None
        try:
            domain_nodes = self._resource_manager.domain_node_sequence(domain_id)
            if self.state_mode == 'sequence':
                seq_indices = list(range(n_logits))
            else:
                mapping = self.domain_state_to_sequence.get(domain_id)
                if not mapping or len(mapping) < n_logits:
                    return None
                seq_indices = [mapping[i] for i in range(n_logits)]

            nodes = [domain_nodes[i] for i in seq_indices]
            g = self._resource_manager.get_global_graph()

            max_mem = np.fromiter((g.nodes[node]['max_memory'] for node in nodes),
                                  dtype=np.float64, count=n_logits)
            used_mem = np.fromiter((g.nodes[node].get('memory', 0) for node in nodes),
                                   dtype=np.float64, count=n_logits)
            mem_ok = (max_mem - (used_mem + task.memory)) >= 0

            def _path_ok(node):
                entry = self.all_paths.get(node)
                if not entry:
                    return False
                transfer_time, _ = entry
                return transfer_time is not None

            path_ok = np.fromiter((_path_ok(node) for node in nodes),
                                  dtype=bool, count=n_logits)
            return mem_ok & path_ok
        except Exception:
            return None

    def select_valid_node(self, task: Task, logits: np.ndarray, domain_id: str, eps: float, return_mask: bool = False):
        """
        Запускает цикл выбора кандидата локально в процессе среды.
        Повторяет логику IndependentPPOAgent._check_node_candidates используя NumPy.
        """
        logits_work = logits.copy()

        # Быстрый prefilter: маскируем явно невозможные узлы
        self._prefilter_calls += 1
        mask = self._prefilter_candidate_mask(task, domain_id, len(logits_work))
        if mask is None:
            self._prefilter_skipped += 1
        elif not np.any(mask):
            self._prefilter_empty += 1
        else:
            self._prefilter_candidates += int(mask.size)
            self._prefilter_masked += int((~mask).sum())
            logits_work[~mask] = -1e9

        # Первоначальный выбор
        action, log_prob, _ = self._choose_action_numpy(logits_work, eps)

        max_frac = None
        avail_bw = None
        n = len(logits)

        # Повторное использование существующей логики проверки ограничений
        if not task.splittable:
            for try_num in range(n):
                idx = int(action)
                # check_node_candidate_constraints возвращает кортеж, берем нужные поля
                ok, _, _, _, _ = self.check_node_candidate_constraints(task, idx, domain_id)

                if ok:
                    max_frac = 1.0
                    break
                elif try_num < n - 1:
                    max_frac = 0.0
                    # Маскируем неудачное действие (-inf) и пробуем снова
                    logits_work[idx] = -1e9
                    action, log_prob, _ = self._choose_action_numpy(logits_work, eps)
                else:
                    if max_frac is None: max_frac = 0.
                    break
        else:
            # Логика для разбиваемой задачи
            required_frac = min(1.5 / self.number_of_domains(), 1.)
            task_alt = get_task_fraction(task, required_frac)
            task_alt.splittable = False

            for try_num in range(n):
                idx = int(action)

                # Проверка ограничений для части задачи
                ok, _, _, _, _ = self.check_node_candidate_constraints(
                    task_alt, idx, domain_id, bandwidth_fraction=required_frac
                )

                if ok:
                    # Если ок, проверяем для полной задачи, чтобы получить актуальные метрики
                    _, _, max_frac, avail_bw, _ = self.check_node_candidate_constraints(
                        task, idx, domain_id
                    )
                    break
                elif try_num < n - 1:
                    max_frac = 0.0
                    # Маскируем и пробуем снова
                    logits_work[idx] = -1e9
                    action, log_prob, _ = self._choose_action_numpy(logits_work, eps)
                else:
                    if max_frac is None: max_frac = 0.
                    break

        action_mask = np.asarray(logits_work > -1e8, dtype=bool)
        if not np.any(action_mask) and 0 <= int(action) < len(action_mask):
            action_mask[int(action)] = True
        if return_mask:
            return int(action), float(log_prob), max_frac, avail_bw, action_mask
        return int(action), float(log_prob), max_frac, avail_bw

    def select_valid_domain(
        self,
        task: Task,
        logits: np.ndarray,
        chosen_nodes: dict[str, int],
        eps: float,
        return_mask: bool = False,
    ):
        """
        Pick a valid hypergraph domain action inside the env process.
        Mirrors IndependentPPOAgent._check_domain_candidates, but uses NumPy.
        """
        logits_work = logits.copy()
        action, log_prob, _ = self._choose_action_numpy(logits_work, eps)

        n = len(logits)
        for try_num in range(n):
            idx = int(action)
            if self.check_domain_candidate_constraints(task, idx, chosen_nodes):
                break
            if try_num < n - 1:
                logits_work[idx] = -1e9
                action, log_prob, _ = self._choose_action_numpy(logits_work, eps)
            else:
                break

        action_mask = np.asarray(logits_work > -1e8, dtype=bool)
        if not np.any(action_mask) and 0 <= int(action) < len(action_mask):
            action_mask[int(action)] = True
        if return_mask:
            return int(action), float(log_prob), action_mask
        return int(action), float(log_prob)
