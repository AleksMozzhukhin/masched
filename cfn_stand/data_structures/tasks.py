import uuid
from pydantic import BaseModel, validator, PositiveInt, Field

import logging
LOG = logging.getLogger(__name__)


def struuid():
    return str(uuid.uuid4())


class Task(BaseModel):
    start_node: str
    start_time: int
    max_response: int
    min_cpu: int
    min_memory: int
    size: int
    duration: int
    splittable: bool = False
    task_id: str = Field(default_factory=struuid)

    class Config:
        exclude = {"task_id", "splittable"}


class InputTasks(BaseModel):
    __root__: list[Task]

    def __iter__(self):
        return iter(self.__root__)

    def append(self, item):
        self.__root__.append(item)

    def __getitem__(self, item):
        return self.__root__[item]


class Tasks:
    def __init__(self, path_to_tasks):
        self._tasks: InputTasks = InputTasks.parse_file(path_to_tasks)

    def get(self, start_time: int, end_time: int) -> list[Task]:
        try:
            return sorted([task for task in self._tasks if start_time <= task.start_time < end_time],
                                  key=lambda task: task.start_time)
        except KeyError:
            return []

    def get_all(self) -> list[Task]:
        try:
            return sorted(self._tasks, key=lambda task: task.start_time)
        except KeyError:
            return []
