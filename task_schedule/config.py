import yaml
import os
from typing import Optional
from pydantic import BaseModel, PositiveInt


class YamlConfig(BaseModel):
    T: int  # time duration of the schedule
    L: list  # cpu usage
    C_min: int  # minimum tasks' duration
    C_max: int  # maximum tasks' duration
    V_min: int  # minimum tasks' volume for transmission
    V_max: int  # maximum tasks' volume for transmission
    G: float  # tasks' degree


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
