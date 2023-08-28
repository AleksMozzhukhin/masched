import networkx as nx
import unittest
from shortest_hop import shortest_route_path

class TestShortestRoutePath(unittest.TestCase):
    def test_shortest_route_path_basic(self):
        # Create a simple graph with 3 nodes and 2 edges
        hg = nx.MultiDiGraph()
        hg.add_edge(0, 1, weight=2)
        hg.add_edge(1, 2, weight=3)

        result = shortest_route_path(hg)

        # Make assertions to verify the correctness of the function's output
        self.assertEqual(result.nodes[0]['next_node'], 1)
        self.assertEqual(result.nodes[1]['next_node'], 2)
        self.assertEqual(result.nodes[2]['next_node'], 0)

    def test_shortest_route_path_single_node(self):
        # Create a graph with a single node
        hg = nx.MultiDiGraph()
        hg.add_node(0)

        result = shortest_route_path(hg)

        # For a single node graph, the next_node attribute should point to itself
        self.assertEqual(result.nodes[0]['next_node'], 0)

    # Add more test cases here to cover various scenarios

if __name__ == '__main__':
    unittest.main()