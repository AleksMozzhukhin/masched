import abc
import networkx
from typing import Optional
from cfn_stand.data_structures import GraphPathElement
from cfn_stand.config import Config


class BasePathCalculator:
    @abc.abstractmethod
    def calculate_transit_route(self,
                                domain_graph: networkx.MultiDiGraph,
                                source: str, destination: str) -> list[GraphPathElement]:
        ...

    @abc.abstractmethod
    def calculate(self,
                  topology: networkx.MultiDiGraph,
                  transit_graph: networkx.MultiDiGraph,
                  domain_graphs: dict[str, networkx.MultiDiGraph],
                  source: str, destination: str) -> list[GraphPathElement]:
        ...

    @abc.abstractmethod
    def calculate_all(self,
                      topology: networkx.MultiDiGraph,
                      transit_graph: networkx.MultiDiGraph,
                      domain_graphs: dict[str, networkx.MultiDiGraph],
                      source: str) -> dict[str, list[GraphPathElement]]:
        ...