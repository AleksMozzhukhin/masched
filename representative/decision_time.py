import networkx as nx
import argparse
import os
import shutil
from random import randint
import copy
import json

def generate_representatives1(G, partitioning):
    """ Select domain representative based on it's closeness to another domain.

        Parameters
        ----------
        G : graph
          A NetworkX graph

        partitioning : list
          List of lists with graph partitioning.

        Returns
        -------
        representatives: list
          List of tuples with nodes selected as representatives in each domain.
        """
    border_select = list()
    for nodesr in partitioning:
        diffr = 0
        for i in nodesr:
            r = list(G.neighbors(i))
            n = [nbs for nbs in r if nbs not in partitioning]
            if len(n) > diffr:
                representative = i
                diffr = len(n)
        border_select.append(representative)
    return border_select

def generate_representatives2(G, partitioning):
    """ Select domain representative based on it's closeness to another domain.

        Parameters
        ----------
        G : graph
          A NetworkX graph

        partitioning : list
          List of lists with graph partitioning.

        Returns
        -------
        representatives: list
          List of tuples with nodes selected as representatives in each domain.
        """
    border_select = list()
    for nodesr in partitioning:
        diffr = 0
        for i in nodesr:
            n = list()
            ik = list()
            r = list(G.neighbors(i))
            ik.append(nx.get_node_attributes(G, 'domain_id')[i])
            for nbs in r:
                if nbs not in partitioning and nx.get_node_attributes(G, 'domain_id')[nbs] not in ik:
                    n.append(nbs)
                    ik.append(nx.get_node_attributes(G, 'domain_id')[nbs])
            if len(n) > diffr:
                representative = i
                diffr = len(n)
        border_select.append(representative)

    return border_select

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path_to_graph', type=str,
                        help='path to the folder that contains the graph file topology.gml and tasks.json')
    args = parser.parse_args()
    G = nx.read_gml(os.path.join(args.path_to_graph, 'topology.gml'))
    G = nx.Graph(G)
    mr = {n: [k for k in nx.get_node_attributes(G, 'domain_id').keys() if nx.get_node_attributes(G, 'domain_id')[k]==n] for n in set(nx.get_node_attributes(G, 'domain_id').values())}
    partitioning = list(mr.values())
    border_select1 = generate_representatives1(G, partitioning)
    border_select2 = generate_representatives2(G, partitioning)


    print(border_select1)
    print(border_select2)

    tasks = json.load(open(os.path.join(args.path_to_graph,'tasks.json')))
    result1 = 0
    result2 = 0
    for task in tasks:
        start_node = task['start_node']
        domain = G.nodes[start_node]['domain_id']

        if start_node in border_select1:
            path_from_node1 = [1]
            domain_representative1 = start_node
        else:
            for i in range(G.number_of_nodes()):
                if G.nodes[str(i)]['domain_id'] == G.nodes[start_node]['domain_id'] and str(i) in border_select1:
                    path_from_node1 = nx.shortest_path(G, source=start_node, target=str(i))
                    domain_representative1 = str(i)
        if start_node in border_select2:
            path_from_node2 = [1]
            domain_representative2 = start_node
        else:
            for i in range(G.number_of_nodes()):
                if G.nodes[str(i)]['domain_id'] == G.nodes[start_node]['domain_id'] and str(i) in border_select2:
                    path_from_node2 = nx.shortest_path(G, source=start_node, target=str(i))
                    domain_representative2 = str(i)
        
        paths1 = []
        for other_representative in border_select1:
            paths1.append(nx.shortest_path(G, source=domain_representative1, target=other_representative)) 
        paths2 = []
        for other_representative in border_select2:
            paths2.append(nx.shortest_path(G, source=domain_representative2, target=other_representative))
         
        longest_path_between_representatives1 = max(paths1, key=len)
        longest_path_between_representatives2 = max(paths2, key=len)

        # constant time for choosing a node in a domain and a domain
        time_for_node_decision = 0.6
        time_for_domain_decision = 0.6

        # constant time for data transmission 
        time_for_exchange = 1

        result1 += ((len(path_from_node1)-1) * time_for_exchange
                + (len(longest_path_between_representatives1)-1) * time_for_exchange 
                + time_for_node_decision
                + (len(longest_path_between_representatives1)-1) * time_for_exchange 
                + time_for_domain_decision)
        
        result2 += ((len(path_from_node2)-1) * time_for_exchange
                + (len(longest_path_between_representatives2)-1) * time_for_exchange 
                + time_for_node_decision
                + (len(longest_path_between_representatives2)-1) * time_for_exchange 
                + time_for_domain_decision)
        
    print("Time for the first type of representative: {:.60g} ms".format(result1/len(tasks)))
    print("Time for the second type of representative: {:.60g} ms".format(result2/len(tasks)))