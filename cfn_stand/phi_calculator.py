import os
import networkx
import matplotlib.pyplot as plt
import numpy as np
import json
from collections import deque
from logging import getLogger
from cfn_stand.config import Config

LOG = getLogger(__name__)


class PhiCalculator:
    _all_phi_values: list[float] = list()
    _episodes_phi_values: list[tuple[float, list[float]]] = list()
    _horizons_phi_values: list[float] = list()
    _plot_number = 0
    _plot_folder = './'
    _history_span = 10000 # TODO configurable
    _coef_cpu = 1 # TODO configurable
    _coef_memory = 1 # TODO configurable
    _coef_node_avg = 1 # TODO configurable
    # node -> list of (timestamp, resource usage for resource in 'cpu', 'memory')
    _horizons_usage_hist: dict[str, deque[tuple[int, dict[str, int]]]] = {}

    @classmethod
    def init(cls, topology: networkx.MultiDiGraph, cur_time=None) -> None:
        nodes = [node for node in topology.nodes() if node != 'graph_data']
        if cur_time is None:
            cur_time = 0
        cls._horizons_usage_hist = {}
        for node in nodes:
            usage = {'cpu': topology.nodes[node].get('cpu') or 0,
                     'memory': topology.nodes[node].get('memory') or 0}
            cls._update_history(node, cur_time - cls._history_span, usage)
        print(f"initialized phi at current time = {cur_time}...") # DEBUG
        # print("init result:", cls._horizons_usage_hist) # DEBUG


    @classmethod
    def set_plot_folder(cls, path: str) -> None:
        cls._plot_folder = path

    @classmethod
    def end_episode(cls) -> None:
        try:
            episode_phi_value = cls._horizons_phi_values.pop()
        except IndexError:
            return
        cls._episodes_phi_values.append((episode_phi_value, cls._horizons_phi_values))
        cls._horizons_phi_values.clear()
        print("clearing usage history...") # DEBUG
        cls._horizons_usage_hist = {}

    @classmethod
    def end_iteration_and_plot_graph(cls) -> None:
        phi_values = (phi for phi, _ in cls._episodes_phi_values)
        cls._all_phi_values.extend(phi_values)
        cls.plot_full(all_iterations=False)
        cls._episodes_phi_values.clear()
        cls._horizons_phi_values.clear()
        cls._plot_number = 0
        print("clearing usage history...") # DEBUG
        cls._horizons_usage_hist = {}

    """
    leave only the latest snapshot of node resources usage among those from cls._history_span ago or before
    """
    @classmethod
    def _clean_history(cls, node: int, cur_time: int):
        _usage_hist = cls._horizons_usage_hist.get(node) or deque()
        while len(_usage_hist) > 1 and _usage_hist[1][0] <= cur_time - cls._history_span:
            removed_item = _usage_hist.popleft()
            # print(f"clean node {node} at {cur_time}: popped {removed_item}") # DEBUG


    @classmethod
    def _update_history(cls, node: int, cur_time: int, usage: dict[str, int]):
        _usage_hist = cls._horizons_usage_hist.get(node) or deque()
        # if len(_usage_hist) != 0:
            # print("c", cur_time, _usage_hist[-1][0]) # DEBUG
        # else:
            # print("c", cur_time, "[no history]") # DEBUG
        assert(len(_usage_hist) == 0 or cur_time >= _usage_hist[-1][0])
        last_usage = None
        if len(_usage_hist) != 0:
            last_usage = _usage_hist[-1][1]

        # adding only if usage changed for this node compared to last record
        if last_usage is None or \
            any(last_usage[rsrc] != usage[rsrc] for rsrc in ('cpu', 'memory')):
            _usage_hist.append((cur_time, usage))
            cls._clean_history(node, cur_time)
        cls._horizons_usage_hist[node] = _usage_hist

    """
    calculate average resource state (remained resource) for node on [cur_time - cls._history_span, cur_time]
    (considering durations between recordings in resource usage history)
    """
    @classmethod
    def _usage_time_average(cls, node: int, cur_time: int) -> dict[str, float]:
        average = {'cpu': 0.0, 'memory': 0.0}
        duration = 0
        _usage_hist = cls._horizons_usage_hist.get(node) or deque()
        print("usage_hist at", node, ":", _usage_hist) # DEBUG
        for i in range(len(_usage_hist), 0, -1):
            if i < len(_usage_hist):
                t1, usage1 = _usage_hist[i]
                t0, _ = _usage_hist[i-1]
            else:
                t1 = cur_time
                t0, usage1 = _usage_hist[i-1]
            if t0 < cur_time - cls._history_span:
                t0 = cur_time - cls._history_span
                # print("===/===/===/===/===", "dur:", duration, ", t1:", t1, ", t0:", t0, ", t1-t0:", t1-t0, ", span:", cls._history_span) # DEBUG
                # assert(i-1 == 0) # DEBUG. if false, then we just clean the history not efficiently, not a serious problem
                assert(duration + t1-t0 == cls._history_span) # DEBUG
            # else:
            #     print("===/===/===/===/===", "dur:", duration, ", t1:", t1, ", t0:", t0, ", t1-t0:", t1-t0, ", span:", cls._history_span) # DEBUG
            dur_add = t1-t0
            assert(dur_add >= 0)
            for rsrc in ['cpu', 'memory']:
                average[rsrc] += usage1[rsrc] * dur_add
            duration += dur_add
            if duration >= cls._history_span:
                assert(duration == cls._history_span)
                break
        assert(duration == cls._history_span)
        for rsrc in ('cpu', 'memory'):
            average[rsrc] = float(average[rsrc]) / duration
        return average

    @classmethod
    def calculate_phi(cls, topology: networkx.MultiDiGraph, cur_time: int, record_usage=True) -> float:
        # calculate phi as it is in problem statement
        nodes = [node for node in topology.nodes() if node != 'graph_data']
        n_nodes = len(nodes)
        phi_value = 0.0

        # calculating alpha*(...) + beta*(...) part of phi value (results also used in the gamma*(...) part)
        coefs = {'cpu': cls._coef_cpu,
                 'memory': cls._coef_memory}
        nodes_usage_sum = {'cpu': 0.0,
                           'memory': 0.0}
        nodes_timeavg_usage_ratios = {}
        for node in nodes:
            usage = {'cpu': topology.nodes[node]['cpu'],
                     'memory': topology.nodes[node]['memory']}
            rsrc_cap = {'cpu': topology.nodes[node]['max_cpu'],
                        'memory': topology.nodes[node]['max_memory']}
            # print("types: max_cpu and cpu:", type(topology.nodes[node]['max_cpu']), type(topology.nodes[node]['cpu']))
            if record_usage:
                # print("before update:", cls._horizons_usage_hist)  # DEBUG
                # print(f"update history in calculate_phi: t={cur_time}, data={usage}") # DEBUG
                cls._update_history(node, cur_time, usage)
                # print("update result:", cls._horizons_usage_hist) # DEBUG
            timeavg_usage = cls._usage_time_average(node, cur_time)
            timeavg_usage_ratio = dict(
                (rsrc, float(timeavg_usage[rsrc]) / rsrc_cap[rsrc]) for rsrc in ('cpu', 'memory')
            )
            for rsrc in ('cpu', 'memory'):
                print(f"timeavg_usage_ratio for node {node} ({rsrc}) at t={cur_time} = "
                      f"{float(timeavg_usage[rsrc]):.4f} / {rsrc_cap[rsrc]:.0f}"
                      f" = {timeavg_usage_ratio[rsrc]:.4f}") # DEBUG
            nodes_timeavg_usage_ratios[node] = timeavg_usage_ratio
            for rsrc in ('cpu', 'memory'):
                nodes_usage_sum[rsrc] += timeavg_usage_ratio[rsrc]

        for rsrc in ('cpu', 'memory'):
            print(f"phi += ab_coef['{rsrc}'] * {nodes_usage_sum[rsrc]:.4f}") # DEBUG
            phi_value += coefs[rsrc] * nodes_usage_sum[rsrc]

        # calculating gamma*(...) part of phi value
        nodes_deviance_sum = {'cpu': 0.0,
                              'memory': 0.0}
        for node in nodes:
            for rsrc in ('cpu', 'memory'):
                print(f"node {node} deviance['{rsrc}'] = ({nodes_timeavg_usage_ratios[node][rsrc]:.4f} - "
                      f"{nodes_usage_sum[rsrc]:.4f} / {n_nodes}) ^ 2 = "
                      f"{pow(nodes_timeavg_usage_ratios[node][rsrc] - nodes_usage_sum[rsrc] / n_nodes, 2):.4f}") # DEBUG
                nodes_deviance_sum[rsrc] += pow(nodes_timeavg_usage_ratios[node][rsrc] \
                                          - nodes_usage_sum[rsrc] / n_nodes, 2)

        for rsrc in ('cpu', 'memory'):
            print(f"phi += c_coef * {nodes_deviance_sum[rsrc]:.4f}") # DEBUG
            phi_value += cls._coef_node_avg * nodes_deviance_sum[rsrc]
        print(f"PHI = {phi_value:.4f}") # DEBUG
        cls._horizons_phi_values.append(phi_value)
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
        pixel = 1/plt.rcParams['figure.dpi']
        figure, ax = plt.subplots(figsize=(1200*pixel, 800*pixel))
        ax.plot(np_linear, np_phi_values, label='phi')
        ax.set_xlabel(x_name)
        ax.set_ylabel('phi value')
        ax.legend()
        plt.savefig(os.path.join(cls._plot_folder, filename))
        plt.close()

    @classmethod
    def plot_full(cls, all_iterations: bool) -> None:
        """
        Plot two graphs:
          1. full graph for all episodes or iterations
          2. averaged graph for all episodes or iterations (one point for every plot period)

        :param all_iterations: if true, plot graph for all iterations. Else, plot only for current iteration
        :return: None
        """
        config = Config.config()
        plot_period = config.plot_period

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
        config = Config.config()
        plot_period = config.plot_period
        cls._plot_number += 1
        episode_phi_values = [phi for phi, _ in cls._episodes_phi_values]

        start = (cls._plot_number - 1) * plot_period
        end = min(cls._plot_number * plot_period, len(episode_phi_values))

        # nonzero_phis = [p for p in episode_phi_values[start:end] if p != 0]
        # LOG.info(f'start = {start} end = {end} zero = {end - start - len(nonzero_phis)} nonzero = {len(nonzero_phis)} zero_fraction = {1 - len(nonzero_phis)/(end - start)}')
        cls._plot(episode_phi_values[start:end], start, end - 1, end - start, 'episode', f'plot_{start}-{end - 1}.png')
