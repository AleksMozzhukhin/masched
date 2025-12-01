from typing import Any
import bisect


class Event:
    def __init__(self, t: int, event_type: str, data: dict[str, Any]):
        self.t = t
        self.event_type = event_type
        self.data = data.copy() if isinstance(data, dict) else data


class Events:
    """
    Event manager.
    """

    def __init__(self):
        self.events: list[Event] = []
        self._timestamps: list[int] = []  # needed due to bisect.insort not having "key" argument before Python 3.10

    def add(self, event: Event):
        pos = bisect.bisect(self._timestamps, event.t)
        self._timestamps.insert(pos, event.t)
        self.events.insert(pos, event)

    def pop(self, idx=0):
        # TODO, if only pop(0) is going to be used, then change the lists to deques
        event = self.events.pop(idx)
        self._timestamps.pop(idx)
        return event
