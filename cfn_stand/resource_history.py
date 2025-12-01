from collections import deque
import networkx

from logging import getLogger
LOG = getLogger(__name__)

# data structure with values of all type of resources:
# dict {'cpu': cpu_value, 'memory': memory_value}
ResourceData = dict[str, int]

class ResourceHistory:
    def __init__(self, topology: networkx.MultiDiGraph, start_time=None):
        # node -> list of (timestamp, resource resources for resource in 'cpu', 'memory')
        self._nodes_resources_hist: dict[str, deque[tuple[int, ResourceData]]] = {}
        self.nodes_capacity: dict[str, ResourceData] = {}

        nodes = [node for node in topology.nodes() if node != 'graph_data']
        if start_time is None:
            start_time = 0
        for node in nodes:
            resources = {'cpu': topology.nodes[node].get('cpu', 0),
                         'memory': topology.nodes[node].get('memory', 0)}
            self.nodes_capacity[node] = {'cpu': topology.nodes[node]['max_cpu'],
                                         'memory': topology.nodes[node]['max_memory']}
            self.update_history(node, start_time, resources)

    def copy(self):
        """
        Fast copy optimized for simulation.
        Creates new deques to isolate structure, but shares immutable data inside.
        """
        new_hist = ResourceHistory.__new__(ResourceHistory)

        # 1. Копируем словарь capacities (это быстро)
        new_hist.nodes_capacity = self.nodes_capacity.copy()

        # 2. Cоздаем НОВЫЙ словарь и НОВЫЕ очереди
        new_hist._nodes_resources_hist = {
            node: history.copy()
            for node, history in self._nodes_resources_hist.items()
        }

        return new_hist

    def get_latest_value(self, node: str) -> ResourceData:
        return self._nodes_resources_hist[node][-1][1]

    def update_history(self, node: str, cur_time: int, resources: ResourceData):
        _resources_hist = self._nodes_resources_hist.get(node) or deque()
        assert(len(_resources_hist) == 0 or cur_time >= _resources_hist[-1][0])

        # if the last record has the same timestamp, remove it
        if len(_resources_hist) != 0 and _resources_hist[-1][0] == cur_time:
            _resources_hist.pop()
            # LOG.debug("resource history: overwriting")

        # adding only if used resources changed for this node compared to last record
        if len(_resources_hist) == 0 or \
                any(_resources_hist[-1][1][rsrc] != resources[rsrc] for rsrc in ('cpu', 'memory')):
            _resources_hist.append((cur_time, resources))
        # else:
            # LOG.debug("resource history: not updating, no changes")
        self._nodes_resources_hist[node] = _resources_hist

    def _time_average(self, node: str, time_start: int, time_end: int) -> dict[str, float]:
        """
        calculate average used resource for node on [time_start, time_end]
        (as integral, considering durations between recordings in resources history)
        """
        _resources_hist = self._nodes_resources_hist.get(node) or deque()
        # LOG.debug(f"resources_hist at {node}: {_resources_hist}")
        assert(time_start >= _resources_hist[0][0])
        if time_end == time_start:
            for t, resources in _resources_hist:
                if t >= time_start:
                    break
            return {k: float(v) for k, v in resources.items()}
        average = {'cpu': 0.0, 'memory': 0.0}
        duration = 0
        # debug_strings = {'cpu': [], 'memory': []}
        for i in range(len(_resources_hist)):
            t0, resources = _resources_hist[i]
            if i < len(_resources_hist) - 1:
                t1, _ = _resources_hist[i+1]
            else:
                # last measurement is before time_end
                t1 = time_end
            if t1 <= time_start:
                # the whole [t0, t1) is earlier than [time_start, time_end)
                continue
            else:
                t0 = max(t0, time_start)
            if t0 >= time_end:
                # the whole [t0, t1) is later than [time_start, time_end)
                break
            else:
                t1 = min(t1, time_end)
            dur_add = t1 - t0
            assert(dur_add >= 0)
            for rsrc in ['cpu', 'memory']:
                average[rsrc] += resources[rsrc] * dur_add
                # if resources[rsrc] > 0:
                #     debug_strings[rsrc].append(f"{resources[rsrc]} * |[{t0}, {t1}]|")
            duration += dur_add
        assert(duration == time_end - time_start)
        for rsrc in ('cpu', 'memory'):
            # LOG.debug(f"average {rsrc} occupied on node {node} = ({' + '.join(debug_strings[rsrc]) or '0.0'}) / {duration}")
            # LOG.debug(f"= {average[rsrc]} / {duration} = {float(average[rsrc]) / duration:.4f}")
            average[rsrc] = float(average[rsrc]) / duration
        return average

class PenaltyHistory:
    def __init__(self):
        self._penalty_hist: deque[tuple[int, float]] = deque()

    def add_penalty(self, cur_time: int, penalty: float):
        assert(len(self._penalty_hist) == 0 or self._penalty_hist[-1][0] <= cur_time)
        self._penalty_hist.append((cur_time, float(penalty)))

    def penalty_sum(self, time_start: int, time_end: int) -> float:
        return sum([penalty for timestamp, penalty in self._penalty_hist
                    if time_start <= timestamp <= time_end])
