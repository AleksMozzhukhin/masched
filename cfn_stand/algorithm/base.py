import abc
import networkx
from typing import Callable
from cfn_stand.data_structures import Task
from cfn_stand.resource_manager import ResourceManager
# from cfn_stand.hash_function.base import BaseHashFunction


class BaseAlgorithm(metaclass=abc.ABCMeta):
    def __init__(self, resource_manager: ResourceManager, phi_func: Callable, experiment_dir: str, model_dir: str):
        self._resource_manager = resource_manager
        self._phi = phi_func
        self._experiment_dir = experiment_dir
        self._model_dir = model_dir
        self._greedy_phi = None

    def set_greedy_phi(self, greedy_phi):
        self._greedy_phi = greedy_phi

    @abc.abstractmethod
    def step(self, topology: networkx.MultiDiGraph, tasks: list[Task], iteration_num: int) -> networkx.MultiDiGraph:
        """
        Main function for algorithm

        :param topology: current topology. May be used freely
        :param tasks: list of current tasks. TODO description which component uses or doesn't use task parameters.
        :param iteration_num: number of iteration
        :return: final actions
        """
        ...
