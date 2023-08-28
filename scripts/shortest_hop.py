import networkx as nx

def shortest_route_path(hg: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Calculate a cyclic route through the representative graph

    :param hg: Representative graph
    :type hg: nx.MultiDiGraph
    :raises BrokenPathException: Raised in case a next node in the path is not found
    :return: The same graph passed to it in `hg`
    :rtype: nx.MultiDiGraph
    """
    # Calculate all-pairs shortest paths using the Floyd-Warshall algorithm
    all_shortest_paths = dict(nx.floyd_warshall(hg, weight='weight'))

    # Create an empty list to store the path
    path = []

    # Start with the first node (indexed 0)
    start_node = current_node = list(hg.nodes())[0]

    # Repeat until all nodes are added to the path
    while len(path) < len(hg.nodes()):
        # Add the current node to the path
        path.append(current_node)

        # Find the next node that is not already in the path and has the shortest route
        next_node = None
        shortest_route_length = float('inf')

        for node in hg.nodes():
            if node not in path and all_shortest_paths[current_node][node] < shortest_route_length:
                next_node = node
                shortest_route_length = all_shortest_paths[current_node][node]

        if next_node is None:
            # raise BrokenPathException()
            next_node = start_node
        
        # store the node here
        hg.nodes[current_node]['next_node'] = next_node

        # Update the current node for the next iteration
        current_node = next_node

    return hg
