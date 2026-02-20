import uuid
from pathlib import Path
from typing import Iterator
from pydantic import BaseModel, field_validator, PositiveInt, Field, RootModel, ValidationInfo

import logging
LOG = logging.getLogger(__name__)


def struuid() -> str:
    return str(uuid.uuid4())


class Flow(BaseModel):
    start: str
    end: str
    all_bandwidth: dict[int, int]
    start_time: int
    end_time: int
    bandwidth: int | None = None
    flow_id: str = Field(default_factory=struuid, exclude=True)

    @field_validator('end')
    @classmethod
    def start_differs_from_end(cls, v: str, info: ValidationInfo) -> str:
        if v == info.data.get('start'):
            raise ValueError('Flow start and end points are same')
        return v

    @field_validator('end_time')
    @classmethod
    def start_before_end(cls, v: int, info: ValidationInfo) -> int:
        if v <= info.data.get('start_time', 0):
            raise ValueError('Flow start and end times are incorrect')
        return v


class InputFlows(RootModel[list[Flow]]):
    def __iter__(self) -> Iterator[Flow]:  # type: ignore[override]
        return iter(self.root)

    def append(self, item: Flow) -> None:
        self.root.append(item)

    def __getitem__(self, item: int) -> Flow:
        return self.root[item]


class Flows:
    def __init__(self, path_to_flows):
        self._flows: InputFlows = InputFlows.model_validate_json(Path(path_to_flows).read_text())

    def get(self, current_time: int) -> list[Flow]:
        try:
            needed_flows = (f for f in self._flows if f.start_time <= current_time < f.end_time)
            result_flows = []
            for flow in needed_flows:
                latest_change = [t for t in flow.all_bandwidth if int(t) <= current_time][-1]
                flow.bandwidth = flow.all_bandwidth[latest_change]
                result_flows.append(flow)
            return result_flows
        except KeyError:
            return []
