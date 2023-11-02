import yaml
import os
from typing import Optional
from pydantic import BaseModel, PositiveInt


class YamlConfig(BaseModel):
    T: int  # time duration of the schedule
    L: float  # cpu usage
    M: float  # max memory usage of a node
    C_min: int  # minimum tasks' duration
    C_max: int  # maximum tasks' duration
    V_min: int  # minimum tasks' volume for transmission
    V_max: int  # maximum tasks' volume for transmission
    G: float  # freedom degree of directive interval
    Splittable: bool  # add splittable tasks
    M_var: float  # memory of each task is initially generated in [x, x*M_var] interval,
                  # then scaled to fit under M * node['max_memory'] memory of target node
    Parts: int  # how many parts can the task be split into
    Fraction: float  # fraction of tasks to combine
                   # if Fraction = 0.5, then half of the tasks will be combined
    Forced_destination: bool

class Config:
    _config: Optional[YamlConfig] = None

    @classmethod
    def load_config(cls, path_to_folder: str) -> None:
        with open(os.path.join(path_to_folder, 'config.yaml'), 'r') as f:
            config_dict = yaml.load(f, Loader=yaml.Loader)

        cls._config = YamlConfig.parse_obj(config_dict)

    @classmethod
    def config(cls) -> Optional[YamlConfig]:
        return cls._config