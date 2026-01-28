import os
import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from collections import defaultdict, Counter

from cfn_stand.config import Config
from cfn_stand.logger import init_logger
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.resource_manager import ResourceManager
from cfn_stand.data_structures.inputs import InputData
from cfn_stand.import_utils import dynamic_import, dynamic_import_function
from cfn_stand.history import HistoryTracker

# Point to the updated greedy class
GREEDY_CLASS = "cfn_stand.algorithm.greedy_run.GreedyAlgorithm"


def run_greedy_and_get_placements(experiment_folder, output_dir):
    """
    Runs the Greedy algorithm and returns the list of placements and tasks.
    """
    print(f"Loading experiment from: {experiment_folder}")
    Config.load_config(experiment_folder)
    config = Config.config()

    # Setup Logging
    log_path = os.path.join(output_dir, "greedy_check.log")
    init_logger(log_path, config.log_level, ["matplotlib"])

    # Setup Components
    phi_func = dynamic_import_function(config.phi)
    path_calculator = dynamic_import(config.path_calculator)
    resource_manager = ResourceManager(
        path_calculator,
        max_part_estimation_steps=config.mate.max_part_estimation_steps,
    )

    # Load Data
    input_data = InputData(experiment_folder)
    topology = input_data.topology.get()
    tasks = input_data.tasks.get_all()
    print(f"Loaded {len(tasks)} tasks and {len(topology.nodes)} nodes.")

    # Init Managers
    resource_manager.initialize_topology(topology)
    PhiCalculator.init_from_config()
    PhiCalculator.init_input_data_values([t.start_time for t in tasks], len(topology.nodes()))
    HistoryTracker.set_result_folder(output_dir)
    PhiCalculator.set_plot_folder(output_dir)

    # Init Greedy
    print("Running Greedy Algorithm...")
    greedy_algo = dynamic_import(
        GREEDY_CLASS,
        resource_manager=resource_manager,
        phi_func=phi_func,
        experiment_dir=output_dir,
        model_dir=None,
    )

    # Run Step
    greedy_algo.step(topology, tasks, iteration_num=0)

    return greedy_algo.placements, tasks, resource_manager


def visualize_distribution(placements, tasks, resource_manager, output_dir):
    """
    Creates visualization of task distribution.
    """
    print("Generating Visualizations...")

    # 1. Map Node -> Domain
    node_to_domain = {}
    global_graph = resource_manager.get_global_graph()
    for node, data in global_graph.nodes(data=True):
        if 'domain_id' in data:
            node_to_domain[node] = data['domain_id']

    # 2. Process Placements
    node_counts = Counter()
    domain_counts = Counter()
    timeline_data = []  # (Time, Node Index, Domain Index)

    valid_placements = 0
    failed_placements = 0

    # Get sorted list of unique nodes for axis mapping
    all_nodes = sorted(list(node_to_domain.keys()))
    node_idx_map = {node: i for i, node in enumerate(all_nodes)}

    # Get sorted list of domains for color mapping
    all_domains = sorted(list(set(node_to_domain.values())))
    domain_idx_map = {dom: i for i, dom in enumerate(all_domains)}

    for task, node in zip(tasks, placements):
        if node is None:
            failed_placements += 1
            continue

        valid_placements += 1
        node_counts[node] += 1
        domain = node_to_domain.get(node, "Unknown")
        domain_counts[domain] += 1

        timeline_data.append({
            'time': task.start_time,
            'node': node,
            'node_idx': node_idx_map[node],
            'domain': domain,
            'task_id': task.task_id
        })

    print(f"Stats: Placed: {valid_placements}, Failed: {failed_placements}")

    # --- Plot 1: Histogram of Tasks per Node (Grouped by Domain) ---
    plt.figure(figsize=(15, 8))

    # Sort nodes by Domain then by Name
    sorted_nodes_by_dom = sorted(all_nodes, key=lambda n: (node_to_domain[n], n))
    counts = [node_counts[n] for n in sorted_nodes_by_dom]
    colors = [plt.cm.tab10(domain_idx_map[node_to_domain[n]] % 10) for n in sorted_nodes_by_dom]

    bars = plt.bar(range(len(sorted_nodes_by_dom)), counts, color=colors)

    # Create legend for domains
    handles = [plt.Rectangle((0, 0), 1, 1, color=plt.cm.tab10(i % 10)) for i in range(len(all_domains))]
    plt.legend(handles, all_domains, title="Domains")

    plt.xlabel("Nodes")
    plt.ylabel("Number of Tasks Placed")
    plt.title("Task Distribution per Node (Greedy)")
    plt.xticks(range(len(sorted_nodes_by_dom)), sorted_nodes_by_dom, rotation=90, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "greedy_node_distribution.png"))
    plt.close()

    # --- Plot 2: Scatter Plot (Time vs Node) ---
    plt.figure(figsize=(12, 8))
    times = [d['time'] for d in timeline_data]
    node_indices = [node_idx_map[d['node']] for d in timeline_data]
    node_colors = [domain_idx_map[d['domain']] for d in timeline_data]

    scatter = plt.scatter(times, node_indices, c=node_colors, cmap='tab10', alpha=0.6, s=20)

    plt.yticks(range(len(all_nodes)), all_nodes, fontsize=6)
    plt.xlabel("Simulation Time")
    plt.ylabel("Node")
    plt.title("Task Placement over Time")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "greedy_timeline.png"))
    plt.close()

    print(f"Plots saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check Greedy Algorithm Distribution")
    parser.add_argument("experiment_folder", help="Path to experiment folder containing config.yaml")
    parser.add_argument("--output", default="greedy_check_results", help="Output directory")

    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    placements, tasks, rm = run_greedy_and_get_placements(args.experiment_folder, args.output)
    visualize_distribution(placements, tasks, rm, args.output)