# greedy_audit.py
import argparse
import inspect
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import matplotlib.pyplot as plt

try:
    import networkx as nx
except Exception:
    nx = None


def _find_first_existing(*paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_int(x, default=0):
    try:
        return int(x)
    except Exception:
        return default


def _try_run_greedy_via_plotter(experiment_dir: str, out_dir: str, force: bool) -> None:
    """
    Try to run greedy 'as plotter.py' without knowing exact function/args in advance.
    Do not break anything: if it fails, just return.
    """
    # Ensure local plotter.py from the repo is importable
    repo_dir = os.path.abspath(os.path.dirname(__file__))
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    try:
        import plotter  # noqa: F401
    except Exception as e:
        print(f"[WARN] Can't import plotter.py рядом со скриптом: {e}")
        return

    import plotter as pl

    # Most likely entry points
    candidates = []
    for name in [
        "load_or_run_greedy",
        "run_greedy_baseline",
        "run_greedy",
        "compute_greedy_baseline",
        "ensure_greedy_baseline",
    ]:
        if hasattr(pl, name) and callable(getattr(pl, name)):
            candidates.append(getattr(pl, name))

    if not candidates:
        print("[WARN] В plotter.py не найдено явной функции запуска greedy (load_or_run_greedy/run_greedy_baseline/...).")
        return

    fn = candidates[0]
    sig = inspect.signature(fn)

    kwargs = {}
    for p in sig.parameters.values():
        n = p.name.lower()

        if n in ("experiment_dir", "experiment_folder", "experiment_path", "results_dir", "root_dir"):
            kwargs[p.name] = experiment_dir
        elif n in ("baseline_dir", "greedy_dir", "out_dir", "output_dir"):
            kwargs[p.name] = out_dir
        elif "force" in n or "recompute" in n or "rerun" in n:
            kwargs[p.name] = force
        # sometimes plotter loads config/tasks/topology itself - then nothing is needed

    try:
        print(f"[INFO] Try run greedy via plotter.{fn.__name__}({', '.join(kwargs.keys())})")
        fn(**kwargs)
    except TypeError as e:
        print(f"[WARN] Не удалось сопоставить аргументы функции {fn.__name__}: {e}")
    except Exception as e:
        print(f"[WARN] plotter.{fn.__name__} упал: {e}")


def _load_tasks_like(tasks_json_path: str):
    """
    Minimal task loading for visualization: need task_id and start_time.
    Task format in your project may differ - adjust mapping if needed.
    """
    data = _load_json(tasks_json_path)
    tasks = []
    if isinstance(data, dict) and "tasks" in data:
        data = data["tasks"]

    for i, t in enumerate(data):
        if not isinstance(t, dict):
            continue
        task_id = t.get("task_id", t.get("id", i))
        start_time = t.get("start_time", t.get("spawn_time", 0))
        tasks.append({"task_id": task_id, "start_time": _safe_int(start_time, 0)})
    return tasks


def _plot_node_hist(node_counts: Counter, out_path: str):
    nodes = list(node_counts.keys())
    vals = [node_counts[n] for n in nodes]
    order = np.argsort(vals)[::-1]
    nodes = [nodes[i] for i in order]
    vals = [vals[i] for i in order]

    plt.figure()
    plt.bar(range(len(nodes)), vals)
    plt.xticks(range(len(nodes)), nodes, rotation=90)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _plot_time_heatmap(assignments, nodes_order, out_path: str, num_bins: int = 80):
    """
    assignments: list of dict {dst_node, start_time, placed}
    """
    placed = [a for a in assignments if a.get("placed", True)]
    if not placed:
        print("[WARN] Нет размещённых задач для heatmap.")
        return

    tmin = min(_safe_int(a.get("start_time", 0)) for a in placed)
    tmax = max(_safe_int(a.get("start_time", 0)) for a in placed)
    if tmax == tmin:
        tmax = tmin + 1

    node_to_row = {n: i for i, n in enumerate(nodes_order)}
    H = np.zeros((len(nodes_order), num_bins), dtype=np.int64)

    for a in placed:
        n = a.get("dst_node")
        if n not in node_to_row:
            continue
        t = _safe_int(a.get("start_time", 0))
        b = int((t - tmin) * num_bins / (tmax - tmin + 1e-9))
        b = max(0, min(num_bins - 1, b))
        H[node_to_row[n], b] += 1

    plt.figure()
    plt.imshow(H, aspect="auto")
    plt.yticks(range(len(nodes_order)), nodes_order)
    plt.xlabel(f"time bins [{tmin}..{tmax}]")
    plt.ylabel("nodes")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _plot_topology_colored(topology_path: str, node_counts: Counter, out_path: str):
    if nx is None:
        print("[WARN] networkx не установлен — пропускаю topology plot.")
        return
    if not os.path.exists(topology_path):
        print("[WARN] topology.gml не найден — пропускаю topology plot.")
        return

    G = nx.read_gml(topology_path)
    values = {str(n): node_counts.get(str(n), 0) for n in G.nodes}
    # layout can be heavy on large graphs
    pos = nx.spring_layout(G, seed=0)

    sizes = []
    colors = []
    for n in G.nodes:
        v = values.get(str(n), 0)
        sizes.append(50 + 30 * v)
        colors.append(v)

    plt.figure()
    nx.draw_networkx_edges(G, pos, alpha=0.25, width=0.8)
    nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=colors)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment-dir", required=True, help="Путь до папки эксперимента")
    ap.add_argument("--out-dir", default=None, help="Куда писать артефакты greedy-аудита (по умолчанию experiment/greedy_baseline)")
    ap.add_argument("--force-rerun", action="store_true", help="Попытаться пересчитать greedy через plotter.py")
    ap.add_argument("--tasks-json", default=None, help="Путь до tasks.json (если не стандартный)")
    ap.add_argument("--topology-gml", default=None, help="Путь до topology.gml (если не стандартный)")
    args = ap.parse_args()

    exp = os.path.abspath(args.experiment_dir)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(exp, "greedy_baseline")
    os.makedirs(out_dir, exist_ok=True)

    if args.force_rerun:
        _try_run_greedy_via_plotter(exp, out_dir, force=True)

    # Look for greedy schedule/placements
    schedule_path = _find_first_existing(
        os.path.join(out_dir, "greedy_schedule.json"),
        os.path.join(out_dir, "greedy_assignments.json"),
    )
    placements_path = _find_first_existing(
        os.path.join(out_dir, "greedy_placements_0-0.json"),
        os.path.join(out_dir, "greedy_placements.json"),
    )

    assignments = []
    if schedule_path:
        sch = _load_json(schedule_path)
        # expected format: {"assignments": [...]} or a plain list
        if isinstance(sch, dict) and "assignments" in sch:
            assignments = sch["assignments"]
        elif isinstance(sch, list):
            assignments = sch
        else:
            # fallback: try to find a list under a key
            for k, v in (sch.items() if isinstance(sch, dict) else []):
                if isinstance(v, list) and v and isinstance(v[0], dict) and "dst_node" in v[0]:
                    assignments = v
                    break

    if not assignments and placements_path:
        # fallback: placements usually only list nodes in task order
        placements = _load_json(placements_path)
        tasks_json_path = args.tasks_json or _find_first_existing(os.path.join(exp, "tasks.json"))
        if tasks_json_path and isinstance(placements, list):
            tasks = _load_tasks_like(tasks_json_path)
            for t, dst in zip(tasks, placements):
                assignments.append(
                    {"task_id": t["task_id"], "start_time": t["start_time"], "dst_node": dst, "placed": True}
                )

    if not assignments:
        raise RuntimeError(
            f"Не нашёл greedy-расписание/размещения в {out_dir}. "
            f"Ожидал greedy_schedule.json или greedy_placements_*.json"
        )

    # Basic audit
    placed = [a for a in assignments if a.get("placed", True)]
    unplaced = [a for a in assignments if not a.get("placed", True)]
    node_counts = Counter(str(a.get("dst_node")) for a in placed)

    print(f"[INFO] assignments total: {len(assignments)}")
    print(f"[INFO] placed: {len(placed)}, unplaced: {len(unplaced)}")
    if unplaced:
        print("[WARN] пример неразмещённых задач (первые 10):")
        for a in unplaced[:10]:
            print("   ", a)

    # Visualizations
    _plot_node_hist(node_counts, os.path.join(out_dir, "greedy_node_hist.png"))

    nodes_order = [n for n, _ in node_counts.most_common()]
    _plot_time_heatmap(assignments, nodes_order, os.path.join(out_dir, "greedy_time_heatmap.png"))

    topology_path = args.topology_gml or _find_first_existing(os.path.join(exp, "topology.gml"))
    if topology_path:
        _plot_topology_colored(topology_path, node_counts, os.path.join(out_dir, "greedy_topology_colored.png"))

    print(f"[INFO] Saved to: {out_dir}")


if __name__ == "__main__":
    main()
