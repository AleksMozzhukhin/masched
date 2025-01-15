import networkx as nx
import argparse
import os
import shutil
import matplotlib.pyplot as plt
import nxmetis
from nxmetis.types import MetisOptions
from random import randint
import numpy as np
import pymetis
import copy

def draw_graph(G, partitioning, alg_name, num):
    fig = plt.figure()
    colors, color_map = [], []
    n = len(partitioning)
    for i in range(n):
        colors.append('#%06X' % randint(0, 0xFFFFFF))
    for node in G:
        for i in range(n):
            if node in partitioning[i]:
                color_map.append(colors[i])
    nx.draw(G, ax=fig.add_subplot(), node_color=color_map, with_labels=True)
    plt.show()

def cut(G, groups, first_group, second_group):
    cut_size = 0
    for edge in G.edges:
        if (edge[0] in groups[first_group] and edge[1] in groups[second_group]) or (edge[1] in groups[first_group] and edge[0] in groups[second_group]):
            cut_size += 1
    return cut_size

def vol(G, groups, group_num):
    degree = 0
    for i in groups[group_num]:
        degree += G.degree(i)
    return degree

def min_cut(G, groups):
    cut_size = 0
    for edge in G.edges:
        for group_num in range(len(groups)):
            if edge[0] in groups[group_num] and edge[1] not in groups[group_num]:
                cut_size += 1
    return cut_size

def ratio_cut(G, groups):
    res = 0
    for i in range(len(groups)):
        for j in range(i, len(groups)):
            if i != j:
                res += cut(G, groups, i, j)/len(groups[i]) + cut(G, groups, i, j)/len(groups[j])
    return res

def normilized_cut(G, groups):
    res = 0
    for i in range(len(groups)):
        for j in range(i, len(groups)):
            if i != j:
                res += cut(G, groups, i, j)/vol(G, groups, i) + cut(G, groups, i, j)/vol(G, groups, j)
    return res

def quotient_cut(G, groups):
    res = 0
    print(len(groups))
    for i in range(len(groups)):
        for j in range(i, len(groups)):
            if i != j:
                res += cut(G, groups, i, j)/min(vol(G, groups, i), vol(G, groups, j))
    return res

def generate_subgraphs(topology, num_of_subgraphs):
        return nxmetis.partition(topology, num_of_subgraphs, options = MetisOptions(ccorder = True))[1]

def swap(G, groups):
    G_tmp_a, G_tmp_b = copy.deepcopy(G), copy.deepcopy(G)
    i, j = randint(0, len(groups)-1), randint(0, len(groups)-1)
    if i == j:
        j = (i + 1) % len(groups)
    i_a, j_b = randint(0, len(groups[i])-1), randint(0, len(groups[j])-1)
    G_tmp_a.remove_nodes_from(list(n for n in G.nodes if (not(n in groups[i]) and n != groups[j][j_b]) or n == groups[i][i_a]))
    G_tmp_b.remove_nodes_from(list(n for n in G.nodes if (not(n in groups[j]) and n != groups[i][i_a]) or n == groups[j][j_b]))
    
    iters = 0
    while (not (nx.is_connected(G_tmp_a) and nx.is_connected(G_tmp_b))):
        if iters > 100:
            return groups
        iters += 1
        G_tmp_a, G_tmp_b = copy.deepcopy(G), copy.deepcopy(G)
        i, j = randint(0, len(groups)-1), randint(0, len(groups)-1)
        if i == j:
            j = (i + 1) % len(groups)
        i_a, j_b = randint(0, len(groups[i])-1), randint(0, len(groups[j])-1)
        G_tmp_a.remove_nodes_from(list(n for n in G.nodes if (not(n in groups[i]) and n != groups[j][j_b]) or n == groups[i][i_a]))
        G_tmp_b.remove_nodes_from(list(n for n in G.nodes if (not(n in groups[j]) and n != groups[i][i_a]) or n == groups[j][j_b]))

    temp = groups[i][i_a]
    groups[i][i_a] = groups[j][j_b]
    groups[j][j_b] = temp
    return groups

def get_partition(G, subgraphs_num, objective):
    prev, iters = 0, 0
    best_groups = []
    groups = generate_subgraphs(G, subgraphs_num)
    while iters < 200:
        #print("groups", groups, objective)
        if objective == 0:
            obj_func = min_cut(G, groups)
        if objective == 1:
            obj_func =  ratio_cut(G, groups)
        if objective == 2:
            obj_func =  normilized_cut(G, groups)
        if objective == 3:
            obj_func = quotient_cut(G, groups)
        if iters == 0:
            prev = obj_func
            best_groups = groups
        if obj_func >= prev:
            if iters > 20:
                return best_groups
        else:
            best_groups = groups
        groups = swap(G, groups)
        iters += 1
        prev  = obj_func
    return groups
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path_to_graph', type=str,
                        help='path to the folder that contains the graph with name topology.gml')
    parser.add_argument('num', type=int,
                        help='number of domains')
    parser.add_argument('type_of_partition', type=int,
                        help='num of partition type: 0 = min_cut, 1 = ratio_cut, 2 = normilized_cut, 3 = quotioent_cut')
    args = parser.parse_args()
    G = nx.read_gml(os.path.join(args.path_to_graph, 'topology.gml'))
    G = nx.Graph(G)
    num = args.num
    partition_type = args.type_of_partition
    partitioning = get_partition(G, num, partition_type)
    draw_graph(G, partitioning, "obj_func_" + str(partition_type), num)
    result_path = os.path.join(args.path_to_graph, str(args.num) + 'domains' + '_' + 'topology')
    if os.path.exists(result_path):
        shutil.rmtree(result_path)
    os.mkdir(result_path)
    nx.write_gml(nx.MultiDiGraph(G), os.path.join(result_path, 'topology.gml'))
    for idx, part in enumerate(partitioning):
        for node in part:
            nx.set_node_attributes(G, {node: {'domain_id': 10000+idx}})
    nx.write_gml(nx.MultiDiGraph(G), os.path.join(result_path, 'topology.gml'))




