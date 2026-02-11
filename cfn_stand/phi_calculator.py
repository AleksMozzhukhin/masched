import os
import networkx
import matplotlib.pyplot as plt
import numpy as np
import copy
from cfn_stand.resource_history import ResourceHistory, PenaltyHistory
from logging import getLogger
from cfn_stand.config import Config

LOG = getLogger(__name__)


class PhiCalculator:
    _all_phi_values: list[float] = list()
    _all_penalties: list[float] = list()
    _episodes_phi_values: list[tuple[float, list[float]]] = list()
    _episodes_penalties: list[tuple[float, list[float]]] = list()
    _horizons_phi_values: list[float] = list()
    _horizons_penalties: list[float] = list()  # in case if we would need to plot something related to penalties
    _train_phi_points: list[tuple[int, float]] = list()
    _train_pen_points: list[tuple[int, float]] = list()
    _val_phi_points: list[tuple[int, float]] = list()
    _val_pen_points: list[tuple[int, float]] = list()
    _last_plot_episode: int = -1
    _plot_number = 0
    _plot_folder = './'
    _plot_period = 500

    _coef_cpu = 1.
    _coef_memory = 1.
    _coef_deviations = 1.
    _resource_deviation_src = []
    _use_penalty = False

    _n_nodes = 1
    _task_start_times = []

    @classmethod
    def add_external_episode_data(cls, phi_val, phi_hist, pen_val, pen_hist):
        """
        Manually add data calculated in worker processes.
        """
        cls._episodes_phi_values.append((phi_val, copy.deepcopy(phi_hist)))
        cls._episodes_penalties.append((pen_val, copy.deepcopy(pen_hist)))

    @classmethod
    def add_train_point(cls, episode_index: int, phi_val: float, pen_val: float) -> None:
        cls._train_phi_points.append((int(episode_index), float(phi_val)))
        cls._train_pen_points.append((int(episode_index), float(pen_val)))

    @classmethod
    def add_validation_point(cls, episode_index: int, phi_val: float, pen_val: float) -> None:
        cls._val_phi_points.append((int(episode_index), float(phi_val)))
        cls._val_pen_points.append((int(episode_index), float(pen_val)))

    @classmethod
    def init_from_config(cls):
        config = Config.config()
        phi_config = config.phi_calculator
        cls._plot_period = config.plot_period

        # IMPORTANT: make this method idempotent.
        # It can be called multiple times (e.g. in multiprocess workers or repeated runs).
        cls._resource_deviation_src = []

        cls._coef_cpu = phi_config.cpu_coef
        cls._coef_memory = phi_config.memory_coef
        cls._coef_deviations = phi_config.deviation_coef
        cls._resource_deviation_src = []
        cls._use_penalty = False
        if phi_config.use_cpu_in_deviation:
            cls._resource_deviation_src.append('cpu')
        if phi_config.use_memory_in_deviation:
            cls._resource_deviation_src.append('memory')
        if phi_config.penalty_calculation == 'phi':
            cls._use_penalty = True
        cls._coef_penalty = config.mate.penalty_scaling


    @classmethod
    def init_input_data_values(cls, task_start_times, n_nodes):
        cls._task_start_times = task_start_times
        cls._n_nodes = n_nodes

    @classmethod
    def set_plot_folder(cls, path: str) -> None:
        cls._plot_folder = path

    @classmethod
    def set_plot_period(cls, plot_period: int) -> None:
        cls._plot_period = int(plot_period) if plot_period is not None else 0

    @classmethod
    def end_episode(cls) -> None:
        try:
            episode_phi_value = cls._horizons_phi_values.pop()
            episode_penalty = cls._horizons_penalties.pop()
        except IndexError:
            return
        cls._episodes_phi_values.append((episode_phi_value, copy.deepcopy(cls._horizons_phi_values)))
        cls._episodes_penalties.append((episode_penalty, copy.deepcopy(cls._horizons_penalties)))
        cls._horizons_phi_values.clear()
        cls._horizons_penalties.clear()

    @classmethod
    def end_iteration(cls) -> None:
        cls._episodes_phi_values.clear()
        cls._horizons_phi_values.clear()
        cls._episodes_penalties.clear()
        cls._horizons_penalties.clear()
        cls._train_phi_points.clear()
        cls._train_pen_points.clear()
        cls._val_phi_points.clear()
        cls._val_pen_points.clear()
        cls._last_plot_episode = -1
        cls._plot_number = 0

    @classmethod
    def calculate_phi(cls, resource_history: ResourceHistory, penalty_history: PenaltyHistory,
                      time_start: int, time_end: int, return_vector: bool = False):
        # calculate phi as it is in problem statement
        nodes = list(resource_history.nodes_capacity.keys())
        n_nodes = len(nodes)
        phi_value = 0.0

        # calculating alpha*(...) and beta*(...) parts of phi value (results also used in the gamma*(...) part)
        coefs = {'cpu': cls._coef_cpu,
                 'memory': cls._coef_memory}
        nodes_usage_sum = {'cpu': 0.0,
                           'memory': 0.0}
        nodes_timeavg_usages = {}
        # debug_strings = {'cpu': [], 'memory': []}
        for node in nodes:
            rsrc_cap: dict[str, int] = resource_history.nodes_capacity[node]  # max_cpu and max_memory
            timeavg_rem = resource_history._time_average(node, time_start, time_end)
            timeavg_usage = dict(
                (rsrc, float(timeavg_rem[rsrc]) / rsrc_cap[rsrc]) for rsrc in ('cpu', 'memory')
            )
            nodes_timeavg_usages[node] = timeavg_usage
            for rsrc in ('cpu', 'memory'):
                nodes_usage_sum[rsrc] += timeavg_usage[rsrc]
                # debug_strings[rsrc].append(f"{timeavg_usage[rsrc]:.4f}")

        # adding alpha*(...) and beta*(...) parts to phi value
        for rsrc in ('cpu', 'memory'):
            # LOG.debug(f"phi({time_start}, {time_end}) += {coefs[rsrc]:.2f} * "
            #           f"[{' + '.join(debug_strings[rsrc])}]")
            # LOG.debug(f" = {coefs[rsrc]:.2f} * {nodes_usage_sum[rsrc]:.4f}")
            phi_value += coefs[rsrc] * nodes_usage_sum[rsrc]

        # calculating gamma*(...) part of phi value
        nodes_deviation_sum = {'cpu': 0.0,
                               'memory': 0.0}
        # debug_strings = {'cpu': [], 'memory': []}
        for node in nodes:
            for rsrc in ('cpu', 'memory'):
                nodes_deviation_sum[rsrc] += pow(nodes_timeavg_usages[node][rsrc] \
                                                 - nodes_usage_sum[rsrc] / n_nodes, 2)
                # debug_strings[rsrc].append(f"({nodes_timeavg_usages[node][rsrc]:.4f} - "
                #                            f"{nodes_usage_sum[rsrc] / n_nodes:.4f})^2")

        for rsrc in cls._resource_deviation_src:
            # LOG.debug(f"phi({time_start}, {time_end}) += {cls._coef_deviations:.2f} * "
            #           f"[{' + '.join(debug_strings[rsrc])}]")
            # LOG.debug(f" = {cls._coef_deviations:.2f} * {nodes_deviation_sum[rsrc]:.4f}")
            phi_value += cls._coef_deviations * nodes_deviation_sum[rsrc]

        # subtract all penalties on [time_start, time_end] from phi
        penalty = penalty_history.penalty_sum(time_start, time_end)
        if cls._use_penalty:
            phi_value += penalty * cls._coef_penalty
        LOG.debug(f"phi({time_start}, {time_end}) += penalty = {penalty}")
        LOG.debug(f"PHI = {phi_value:.4f}")
        phi_vector = (nodes_usage_sum['cpu'], nodes_usage_sum['memory'],
                      nodes_deviation_sum['cpu'], nodes_deviation_sum['memory'], penalty)
        cls._horizons_phi_values.append(phi_value)
        cls._horizons_penalties.append(penalty * cls._coef_penalty)
        if return_vector:
            return phi_value, phi_vector
        else:
            return phi_value

    @classmethod
    def calculate_phi_normalized(cls, resource_history: ResourceHistory, penalty_history: PenaltyHistory,
                                 time_start: int, time_end: int, return_vector: bool = False):
        # calculate phi as it is in problem statement
        nodes = list(resource_history.nodes_capacity.keys())
        n_nodes = len(nodes)
        phi_value = 0.0

        # calculating alpha*(...) and beta*(...) parts of phi value (results also used in the gamma*(...) part)
        coefs = {'cpu': cls._coef_cpu,
                 'memory': cls._coef_memory}
        nodes_usage_sum = {'cpu': 0.0,
                           'memory': 0.0}
        nodes_timeavg_usages = {}
        # debug_strings = {'cpu': [], 'memory': []}
        for node in nodes:
            rsrc_cap: dict[str, int] = resource_history.nodes_capacity[node]  # max_cpu and max_memory
            timeavg_rem = resource_history._time_average(node, time_start, time_end)
            timeavg_usage = dict(
                (rsrc, float(timeavg_rem[rsrc]) / rsrc_cap[rsrc]) for rsrc in ('cpu', 'memory')
            )
            nodes_timeavg_usages[node] = timeavg_usage
            for rsrc in ('cpu', 'memory'):
                nodes_usage_sum[rsrc] += timeavg_usage[rsrc]
                # debug_strings[rsrc].append(f"{timeavg_usage[rsrc]:.4f}")

        # adding alpha*(...) and beta*(...) parts to phi value
        for rsrc in ('cpu', 'memory'):
            # LOG.debug(f"phi({time_start}, {time_end}) += {coefs[rsrc]:.2f} * "
            #           f"[{' + '.join(debug_strings[rsrc])}]")
            # LOG.debug(f" = {coefs[rsrc]:.2f} * {nodes_usage_sum[rsrc]:.4f}")
            phi_value += coefs[rsrc] * nodes_usage_sum[rsrc]

        # calculating gamma*(...) part of phi value
        nodes_deviation_sum = {'cpu': 0.0,
                               'memory': 0.0}
        # debug_strings = {'cpu': [], 'memory': []}
        for node in nodes:
            for rsrc in ('cpu', 'memory'):
                nodes_deviation_sum[rsrc] += pow(nodes_timeavg_usages[node][rsrc] \
                                                 - nodes_usage_sum[rsrc] / n_nodes, 2)
                # debug_strings[rsrc].append(f"({nodes_timeavg_usages[node][rsrc]:.4f} - "
                #                            f"{nodes_usage_sum[rsrc] / n_nodes:.4f})^2")

        for rsrc in ('cpu', 'memory'):
            nodes_deviation_sum[rsrc] /= cls._n_nodes
            nodes_usage_sum[rsrc] /= cls._n_nodes

        for rsrc in cls._resource_deviation_src:
            # LOG.debug(f"phi({time_start}, {time_end}) += {cls._coef_deviations:.2f} * "
            #           f"[{' + '.join(debug_strings[rsrc])}]")
            # LOG.debug(f" = {cls._coef_deviations:.2f} * {nodes_deviation_sum[rsrc]:.4f}")
            phi_value += cls._coef_deviations * nodes_deviation_sum[rsrc]

        num_tasks_spawned_in_interval = sum(1 for t in cls._task_start_times if time_start <= t <= time_end)
        # subtract all penalties on [time_start, time_end] from phi
        penalty = penalty_history.penalty_sum(time_start, time_end) / num_tasks_spawned_in_interval
        if cls._use_penalty:
            phi_value += penalty * cls._coef_penalty
        LOG.debug(f"phi({time_start}, {time_end}) += penalty = {penalty}")
        LOG.debug(f"PHI = {phi_value:.4f}")
        phi_vector = (nodes_usage_sum['cpu'], nodes_usage_sum['memory'],
                      nodes_deviation_sum['cpu'], nodes_deviation_sum['memory'], penalty)
        cls._horizons_phi_values.append(phi_value)
        cls._horizons_penalties.append(penalty * cls._coef_penalty)
        if return_vector:
            return phi_value, phi_vector
        else:
            return phi_value

    @classmethod
    def calculate_max_value(cls, topology: networkx.MultiDiGraph) -> float:
        # calculate phi but as just maximum link utilization instead
        maximum: int = 0
        for edge in topology.edges(data=True):
            _, _, edge_data = edge
            value = edge_data['current_bandwidth']
            if value > maximum:
                maximum = value
        cls._horizons_phi_values.append(maximum)
        return maximum

    @classmethod
    def _plot(cls, values: list, start: int, end: int, amount: int, x_name: str, filename: str):
        np_phi_values = np.array(values)
        np_linear = np.linspace(start, end, amount)
        pixel = 1 / plt.rcParams['figure.dpi']
        figure, ax = plt.subplots(figsize=(1200 * pixel, 800 * pixel))
        ax.plot(np_linear, np_phi_values, label='phi', marker='o', markersize=3)
        ax.set_xlabel(x_name)
        ax.set_ylabel('phi value')
        ax.legend()
        plt.savefig(os.path.join(cls._plot_folder, filename))
        plt.close()

    @classmethod
    def _plot_train_val(cls, train_points: list[tuple[int, float]], val_points: list[tuple[int, float]],
                        x_name: str, y_name: str, filename: str) -> None:
        if not train_points and not val_points:
            return
        pixel = 1 / plt.rcParams['figure.dpi']
        figure, ax = plt.subplots(figsize=(1200 * pixel, 800 * pixel))
        if train_points:
            train_x, train_y = zip(*train_points)
            ax.plot(train_x, train_y, label='train', marker='o', markersize=3)
        if val_points:
            val_x, val_y = zip(*val_points)
            ax.plot(val_x, val_y, label='validation', marker='s', markersize=4)
        ax.set_xlabel(x_name)
        ax.set_ylabel(y_name)
        ax.legend()
        plt.savefig(os.path.join(cls._plot_folder, filename))
        plt.close()

    @classmethod
    def plot_train_validation(cls) -> None:
        """
        Plot two graphs for the latest interval:
          - phi (train vs validation)
          - penalty (train vs validation)
        """
        if not cls._train_phi_points and not cls._val_phi_points:
            return

        # Plot full history to show training dynamics across episodes
        all_points = cls._train_phi_points + cls._val_phi_points
        if not all_points:
            return
        start_episode = min(p[0] for p in all_points)
        end_episode = max(p[0] for p in all_points)

        train_phi = list(cls._train_phi_points)
        val_phi = list(cls._val_phi_points)
        train_pen = list(cls._train_pen_points)
        val_pen = list(cls._val_pen_points)

        if train_phi or val_phi:
            cls._plot_train_val(train_phi, val_phi, 'episode',
                                'phi value', f'plot_{start_episode}-{end_episode}.png')
        if train_pen or val_pen:
            cls._plot_train_val(train_pen, val_pen, 'episode',
                                'penalty', f'penalty_{start_episode}-{end_episode}.png')

        cls._last_plot_episode = end_episode

    @classmethod
    def plot_full(cls, all_iterations: bool) -> None:
        """
        Plot two graphs:
          1. full graph for all episodes or iterations
          2. averaged graph for all episodes or iterations (one point for every plot period)

        :param all_iterations: if true, plot graph for all iterations. Else, plot only for current iteration
        :return: None
        """
        plot_period = cls._plot_period

        if all_iterations:
            phi_values = cls._all_phi_values
        else:
            phi_values = [phi for phi, _ in cls._episodes_phi_values]

        if not phi_values:
            return

        averaged_values = []
        number_of_points = (len(phi_values) // plot_period)
        if len(phi_values) % plot_period != 0:
            number_of_points += 1

        for i in range(number_of_points):
            start = i * plot_period
            end = min((i + 1) * plot_period, len(phi_values))
            averaged_values.append(sum(phi_values[start:end]) / (end - start))

        # full graph
        cls._plot(phi_values, 0, len(phi_values) - 1, len(phi_values), 'episode', f'plot_0-{len(phi_values)}.png')

        # averaged graph
        cls._plot(averaged_values, 0, len(averaged_values) - 1, len(averaged_values), 'episode batch',
                  'plot_averaged.png' if not all_iterations else 'plot_averaged_full.png')

    @classmethod
    def plot_result(cls) -> None:
        """
        Plot graph for one plot period

        :return: None
        """
        plot_period = cls._plot_period
        if not cls._episodes_phi_values or not cls._episodes_penalties:
            # Nothing to plot yet.
            return
        cls._plot_number += 1
        episode_phi_values = [phi for phi, _ in cls._episodes_phi_values]
        episode_penalties = [pen for pen, _ in cls._episodes_penalties]
        # plot how phi changes during episode for currently last episode (so 1 graph per plot period)
        _, phi_horizon_values = cls._episodes_phi_values[-1]
        # plot how phi changes during episode not including penalty
        _, pen_horizon_values = cls._episodes_penalties[-1]
        phi_values_without_penalty = [phi - pen for phi, pen in zip(phi_horizon_values, pen_horizon_values)]

        start = (cls._plot_number - 1) * plot_period
        end_phi = min(cls._plot_number * plot_period, start + len(episode_phi_values))
        end_pen = min(cls._plot_number * plot_period, start + len(episode_penalties))

        cls._plot(episode_phi_values,
                  start, end_phi - 1, end_phi - start,
                  'episode', f'plot_{start}-{end_phi - 1}.png')
        cls._plot(episode_penalties,
                  start, end_pen - 1, end_pen - start,
                  'episode', f'penalty_{start}-{end_pen - 1}.png')
        cls._plot(phi_horizon_values, 0, len(phi_horizon_values) - 1, len(phi_horizon_values),
                  'task number', f'episode_dynamic_{cls._plot_number * plot_period}')
        cls._plot(phi_values_without_penalty, 0, len(phi_values_without_penalty) - 1, len(phi_values_without_penalty),
                  'task number', f'episode_dynamic_no_penalty_{cls._plot_number * plot_period}')

        cls._episodes_phi_values.clear()
        cls._episodes_penalties.clear()
