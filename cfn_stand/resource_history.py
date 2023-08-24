from collections import deque
import networkx


class ResourceHistory:
    def __init__(self, topology: networkx.MultiDiGraph, start_time=None):
        # node -> list of (timestamp, resource resources for resource in 'cpu', 'memory')
        self._nodes_resources_hist: dict[str, deque[tuple[int, dict[str, int]]]] = {}
        self.nodes_capacity: dict[str, dict[str, int]] = {}
        # self._history_span = 10000

        nodes = [node for node in topology.nodes() if node != 'graph_data']
        if start_time is None:
            start_time = 0
        for node in nodes:
            resources = {'cpu': topology.nodes[node].get('cpu', 0),
                         'memory': topology.nodes[node].get('memory', 0)}
            self.nodes_capacity[node] = {'cpu': topology.nodes[node]['max_cpu'],
                                         'memory': topology.nodes[node]['max_memory']}
            self.update_history(node, start_time, resources)

    # def reset(self, topology: networkx.MultiDiGraph, cur_time=None):
    #     nodes = [node for node in topology.nodes() if node != 'graph_data']
    #     if cur_time is None:
    #         cur_time = 0
    #     self._nodes_resources_hist = {}
    #     for node in nodes:
    #         resources = {'cpu': topology.nodes[node].get('cpu', 0),
    #                  'memory': topology.nodes[node].get('memory', 0)}
    #         self._update_history(node, cur_time - self._history_span, resources)
    #     print(f"initialized history at current time = {cur_time}...")  # DEBUG

    # """
    # leave only the latest snapshot of node resources among those from cls._history_span ago or before
    # """
    # def _clean_history(self, node: str, cur_time: int):
    #     _resources_hist = self._nodes_resources_hist.get(node) or deque()
    #     while len(_resources_hist) > 1 and _resources_hist[1][0] <= cur_time - self._history_span:
    #         removed_item = _resources_hist.popleft()
    #         # print(f"clean node {node} at {cur_time}: popped {removed_item}") # DEBUG

    def update_history(self, node: str, cur_time: int, resources: dict[str, int]):
        _resources_hist = self._nodes_resources_hist.get(node) or deque()
        # if len(_resources_hist) != 0:
        # print("c", cur_time, _resources_hist[-1][0]) # DEBUG
        # else:
        # print("c", cur_time, "[no history]") # DEBUG
        assert(len(_resources_hist) == 0 or cur_time >= _resources_hist[-1][0])

        # if the last record has the same timestamp, remove it
        last_rec_time = None
        if len(_resources_hist) != 0:
            last_rec_time = _resources_hist[-1][0]
        if last_rec_time is not None and last_rec_time == cur_time:
            _resources_hist.pop()

        last_rec = None
        if len(_resources_hist) != 0:
            last_rec = _resources_hist[-1][1]

        # adding only if used resources changed for this node compared to last record
        if last_rec is None or \
                any(last_rec[rsrc] != resources[rsrc] for rsrc in ('cpu', 'memory')):
            _resources_hist.append((cur_time, resources))
        self._nodes_resources_hist[node] = _resources_hist

    def _time_average(self, node: str, time_start: int, time_end: int) -> dict[str, float]:
        """
        calculate average used resource for node on [time_start, time_end]
        (as integral, considering durations between recordings in resources history)
        """
        average = {'cpu': 0.0, 'memory': 0.0}
        if time_end == time_start:
            return average
        duration = 0
        _resources_hist = self._nodes_resources_hist.get(node) or deque()
        # print("resources_hist at", node, ":", _resources_hist) # DEBUG
        assert(time_start >= _resources_hist[0][0])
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
            duration += dur_add
        assert(duration == time_end - time_start)
        for rsrc in ('cpu', 'memory'):
            average[rsrc] = float(average[rsrc]) / duration
        return average

    # """
    # calculate average used resource for node on [cur_time - cls._history_span, cur_time]
    # (considering durations between recordings in resource resources history)
    # """
    # def _time_average_recent(self, node: str, cur_time: int) -> dict[str, float]:
    #     average = {'cpu': 0.0, 'memory': 0.0}
    #     duration = 0
    #     _resources_hist = self._nodes_resources_hist.get(node) or deque()
    #     # print("resources_hist at", node, ":", _resources_hist) # DEBUG
    #     for i in range(len(_resources_hist), 0, -1):
    #         if i < len(_resources_hist):
    #             t1, resources1 = _resources_hist[i]
    #             t0, _ = _resources_hist[i - 1]
    #         else:
    #             t1 = cur_time
    #             t0, resources1 = _resources_hist[i - 1]
    #         if t0 < cur_time - self._history_span:
    #             t0 = cur_time - self._history_span
    #             # print("===/===/===/===/===", "dur:", duration, ", t1:", t1, ", t0:", t0, ", t1-t0:", t1-t0, ", span:", cls._history_span) # DEBUG
    #             # assert(i-1 == 0) # DEBUG. if false, then we just clean the history not efficiently, not a serious problem
    #             assert (duration + t1 - t0 == self._history_span)  # DEBUG
    #         # else:
    #         #     print("===/===/===/===/===", "dur:", duration, ", t1:", t1, ", t0:", t0, ", t1-t0:", t1-t0, ", span:", cls._history_span) # DEBUG
    #         dur_add = t1 - t0
    #         assert(dur_add >= 0)
    #         for rsrc in ['cpu', 'memory']:
    #             average[rsrc] += resources1[rsrc] * dur_add
    #         duration += dur_add
    #         if duration >= self._history_span:
    #             assert (duration == self._history_span)
    #             break
    #     assert (duration == self._history_span)
    #     for rsrc in ('cpu', 'memory'):
    #         average[rsrc] = float(average[rsrc]) / duration
    #     return average