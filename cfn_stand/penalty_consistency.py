import copy
import math

from cfn_stand.resource_manager import ResourceManager
from cfn_stand.utils import divide_int


def normalize_node_id(node_id, nodes):
    if node_id in nodes:
        return node_id
    node_str = str(node_id)
    if node_str in nodes:
        return node_str
    try:
        node_int = int(node_id)
        if node_int in nodes:
            return node_int
    except Exception:
        pass
    return None


def parse_split_nodes(value):
    pairs = []
    if not isinstance(value, str):
        return pairs
    parts = [p for p in value.strip().split() if p]
    for part in parts:
        if ":" not in part:
            continue
        node_raw, frac_raw = part.split(":", 1)
        try:
            frac = float(frac_raw)
        except Exception:
            continue
        pairs.append((node_raw, frac))
    return pairs


def calc_penalty(task, constraints_details, penalty_type):
    constr = constraints_details or {}

    if penalty_type == "if_placed":
        penalty_not_placed = lambda: 0.2
        return (not constr.get("placed", False)) * penalty_not_placed()

    if penalty_type == "constraints_verbose":
        penalty_memory_overload = lambda x: x * 0.3
        penalty_path_unavailable = lambda: 0.2
        penalty_deadline_miss = lambda x: x * 0.3
        penalty_cant_split = lambda: 0.4

        if constr.get("placed", False):
            return 0.0
        if not task.splittable:
            return (constr.get("memory_overload", 0) > 0) * penalty_memory_overload(
                constr.get("memory_overload_ratio", 0.0)
            ) + constr.get("path_not_found", False) * penalty_path_unavailable() + constr.get(
                "not_schedulable", False
            ) * penalty_deadline_miss(
                float(constr.get("deadline_miss", 0.0)) / float(task.max_response)
            )
        return penalty_cant_split()

    if penalty_type == "legacy":
        penalty_memory_overload = lambda x: x * 0.5
        penalty_path_unavailable = lambda: 0.2
        penalty_not_schedulable = lambda: 0.2
        penalty_cant_split = lambda: 0.2

        if constr.get("placed", False):
            return 0.0
        if not task.splittable:
            return (constr.get("memory_overload", 0) > 0) * penalty_memory_overload(
                constr.get("memory_overload_ratio", 0.0)
            ) + constr.get("path_not_found", False) * penalty_path_unavailable() + constr.get(
                "not_schedulable", False
            ) * penalty_not_schedulable()
        return penalty_cant_split()

    if penalty_type == "constraints":
        penalty_memory_overload = lambda: 0.2
        penalty_path_unavailable = lambda: 0.2
        penalty_not_schedulable = lambda: 0.2
        penalty_cant_split = lambda: 0.4

        if constr.get("placed", False):
            return 0.0
        if not task.splittable:
            return (constr.get("memory_overload", 0) > 0) * penalty_memory_overload() + constr.get(
                "path_not_found", False
            ) * penalty_path_unavailable() + constr.get("not_schedulable", False) * penalty_not_schedulable()
        return penalty_cant_split()

    if penalty_type == "constraints_verbose_v2":
        penalty_not_placed = lambda: 0.2 / 2
        penalty_memory_overload = lambda x: x * 0.3 / 2
        penalty_path_unavailable = lambda: 0.2 / 2
        penalty_deadline_miss = lambda x: x * 0.3 / 2
        penalty_cant_split = lambda: 0.4 / 2

        if constr.get("placed", False):
            return 0.0
        if not task.splittable:
            return penalty_not_placed() + (constr.get("memory_overload", 0) > 0) * penalty_memory_overload(
                constr.get("memory_overload_ratio", 0.0)
            ) + constr.get("path_not_found", False) * penalty_path_unavailable() + constr.get(
                "not_schedulable", False
            ) * penalty_deadline_miss(
                float(constr.get("deadline_miss", 0.0)) / float(task.max_response)
            )
        return penalty_not_placed() + penalty_cant_split()

    penalty_not_placed = lambda: 0.2
    return (not constr.get("placed", False)) * penalty_not_placed()


def compute_last_time(resource_manager, phi_final_interval):
    if phi_final_interval == "last_finish":
        return int(resource_manager.get_last_event_time())
    if phi_final_interval == "last_finish_or_spawn":
        return int(max(resource_manager.get_last_event_time(), resource_manager.latest_task_spawn))
    return int(resource_manager.latest_task_deadline)


def replay_schedule_penalty(tasks, chosen_nodes, topology, path_calculator, cfg):
    rm = ResourceManager(path_calculator, max_part_estimation_steps=cfg.mate.max_part_estimation_steps)
    rm.initialize_topology(topology)

    penalty_type = str(cfg.mate.penalty_type)
    use_penalty = bool(cfg.mate.penalty)
    penalty_verbose = penalty_type != "if_placed"

    tasks_sorted = sorted(tasks, key=lambda t: t.start_time)
    if len(chosen_nodes) < len(tasks_sorted):
        tasks_sorted = tasks_sorted[:len(chosen_nodes)]

    global_nodes = set(rm.get_global_graph().nodes)

    for task, choice in zip(tasks_sorted, chosen_nodes):
        cur_time = int(task.start_time)
        rm.perform_events(cur_time)
        rm.update_time_bounds(task)
        all_paths = rm.calculate_all_transfer_times(task)

        if task.splittable:
            split_pairs = parse_split_nodes(choice)
            if not split_pairs:
                constraints_details = {"placed": False}
                if use_penalty:
                    penalty = float(calc_penalty(task, constraints_details, penalty_type))
                    rm.penalty_history.add_penalty(cur_time, penalty)
                continue

            nodes = []
            fracs = []
            for node_raw, frac in split_pairs:
                node = normalize_node_id(node_raw, global_nodes)
                if node is None:
                    raise RuntimeError(f"Unknown node id in split: {node_raw}")
                nodes.append(node)
                fracs.append(frac)

            cpu_parts = divide_int(task.cpu, fracs)
            size_parts = divide_int(task.size, fracs)
            all_slices_placed = True

            for node, frac, cpu_part, size_part in zip(nodes, fracs, cpu_parts, size_parts):
                if cpu_part == 0:
                    continue
                task_part = copy.deepcopy(task)
                task_part.cpu = cpu_part
                task_part.size = size_part

                path = all_paths.get(node, (None, None))[1]
                avail_bw = rm.calculate_available_bandwidth(path)
                if math.isinf(avail_bw):
                    bw_to_take = float("inf")
                else:
                    bw_to_take = math.floor(avail_bw * frac)

                placed, constraints_details, *_ = rm.deploy_task(
                    cur_time,
                    task_part,
                    node,
                    path=path,
                    bandwidth_to_take=bw_to_take,
                    calculate_penalty=(use_penalty and penalty_verbose),
                )
                all_slices_placed = all_slices_placed and placed

            constraints_details = {"placed": all_slices_placed}
            if use_penalty:
                penalty = float(calc_penalty(task, constraints_details, penalty_type))
                rm.penalty_history.add_penalty(cur_time, penalty)
        else:
            node = normalize_node_id(choice, global_nodes)
            if node is None:
                raise RuntimeError(f"Unknown node id: {choice}")
            path = all_paths.get(node, (None, None))[1]
            placed, constraints_details, *_ = rm.deploy_task(
                cur_time,
                task,
                node,
                path=path,
                calculate_penalty=(use_penalty and penalty_verbose),
            )
            if use_penalty:
                penalty = float(calc_penalty(task, constraints_details, penalty_type))
                rm.penalty_history.add_penalty(cur_time, penalty)

    last_time = compute_last_time(rm, cfg.mate.phi_final_interval)
    rm.perform_events(last_time + 1)
    return float(rm.penalty_history.penalty_sum(0, last_time))
