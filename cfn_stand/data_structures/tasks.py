import uuid
from pathlib import Path
from typing import Iterator
from pydantic import BaseModel, Field, RootModel

import logging

LOG = logging.getLogger(__name__)


def struuid() -> str:
    return str(uuid.uuid4())


class Task(BaseModel):
    start_node: str
    start_time: int
    max_response: int
    cpu: int
    memory: int
    size: int
    splittable: bool = Field(default=False, exclude=True)
    task_id: str = Field(default_factory=struuid, exclude=True)

    # used if PPOAgent = MockPPOAgent and task is not splittable
    forced_dst_node: str = Field(default='', exclude=True)

    # used if PPOAgent = MockPPOAgent and task is splittable
    forced_dst_node_split: dict[str, float] = Field(default_factory=dict, exclude=True)


class InputTasks(RootModel[list[Task]]):
    def __iter__(self) -> Iterator[Task]:  # type: ignore[override]
        return iter(self.root)

    def append(self, item: Task) -> None:
        self.root.append(item)

    def __getitem__(self, item: int) -> Task:
        return self.root[item]


class Tasks:
    def __init__(self, path_to_tasks):
        self._tasks: InputTasks = InputTasks.model_validate_json(Path(path_to_tasks).read_text())

    def get(self, start_time: int, end_time: int) -> list[Task]:
        try:
            return sorted(
                [task for task in self._tasks if start_time <= task.start_time < end_time],
                key=lambda task: task.start_time
            )
        except KeyError:
            return []

    def get_all(self) -> list[Task]:
        try:
            return sorted(self._tasks, key=lambda task: task.start_time)
        except KeyError:
            return []
