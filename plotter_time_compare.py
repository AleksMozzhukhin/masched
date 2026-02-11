import argparse
import json
import os
from glob import glob
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cfn_stand.config import Config
from plotter import collect_rl_series, METRIC_PHI, load_or_run_greedy, prepare_result_folder


TIME_FILE_PATTERNS = (
    "episode_time_sec.jsonl",
    "episode_time_sec.json",
    "episode_time.jsonl",
    "episode_time.json",
)


def _add_time_point(storage: Dict[int, float], episode, elapsed) -> None:
    try:
        ep = int(episode)
        val = float(elapsed)
    except (TypeError, ValueError):
        return
    storage[ep] = val


def _parse_time_payload(payload, storage: Dict[int, float]) -> None:
    if isinstance(payload, list):
        if all(isinstance(v, (int, float)) for v in payload):
            for idx, val in enumerate(payload):
                _add_time_point(storage, idx, val)
        elif all(isinstance(v, dict) for v in payload):
            for item in payload:
                ep = item.get("episode", item.get("ep"))
                elapsed = item.get("elapsed_sec", item.get("elapsed", item.get("time_sec", item.get("time"))))
                _add_time_point(storage, ep, elapsed)
        return

    if isinstance(payload, dict):
        if "episode_times" in payload and isinstance(payload["episode_times"], list):
            _parse_time_payload(payload["episode_times"], storage)
            return
        if "times" in payload and isinstance(payload["times"], list):
            _parse_time_payload(payload["times"], storage)
            return
        if "episode" in payload or "ep" in payload:
            ep = payload.get("episode", payload.get("ep"))
            elapsed = payload.get("elapsed_sec", payload.get("elapsed", payload.get("time_sec", payload.get("time"))))
            _add_time_point(storage, ep, elapsed)
            return
        for key, val in payload.items():
            _add_time_point(storage, key, val)


def load_time_map(iteration_dir: str) -> Dict[int, float]:
    candidates: List[str] = []
    for pattern in TIME_FILE_PATTERNS:
        candidates.extend(glob(os.path.join(iteration_dir, pattern)))

    if not candidates:
        candidates = glob(os.path.join(iteration_dir, "episode_time*.json*"))

    if not candidates:
        raise RuntimeError(f"No episode time logs found in: {iteration_dir}")

    storage: Dict[int, float] = {}
    for path in sorted(set(candidates)):
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
        except OSError:
            continue

        if not raw:
            continue

        if raw.startswith("[") or raw.startswith("{"):
            try:
                payload = json.loads(raw)
                _parse_time_payload(payload, storage)
                continue
            except json.JSONDecodeError:
                pass

        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            _parse_time_payload(payload, storage)

    if not storage:
        raise RuntimeError(f"No valid time entries found in: {iteration_dir}")
    return storage


def strict_episode_indices(run_dir: str, num_points: int) -> List[int]:
    cfg = None
    cfg_path = os.path.join(run_dir, "config.yaml")
    if os.path.exists(cfg_path):
        Config.load_config(run_dir)
        cfg = Config.config()

    if not cfg or not getattr(cfg, "mate", None):
        return list(range(num_points))

    mate_cfg = cfg.mate
    if bool(getattr(mate_cfg, "detailed_mode", False)):
        period = 1
    else:
        period = int(getattr(mate_cfg, "strict_test_period", 0) or 0)

    if period <= 0:
        return list(range(num_points))

    return [i * period for i in range(num_points)]


def map_times(times_by_episode: Dict[int, float], point_indices: List[int]) -> List[float]:
    values: List[float] = []
    for idx in point_indices:
        if idx not in times_by_episode:
            break
        values.append(float(times_by_episode[idx]))
    return values


def block_average(values: List[float], x_values: List[float], window: int) -> Tuple[List[float], List[float]]:
    if window <= 1:
        return values, x_values
    averaged: List[float] = []
    x_out: List[float] = []
    for start in range(0, len(values), window):
        end = min(start + window, len(values))
        block = values[start:end]
        averaged.append(sum(block) / len(block))
        x_out.append(x_values[end - 1])
    return averaged, x_out


def resolve_run_and_iteration(path: str, iteration_name: str) -> Tuple[str, str]:
    run_dir = os.path.abspath(path)
    if os.path.isdir(run_dir) and os.path.basename(run_dir).startswith("iteration"):
        iteration_dir = run_dir
        run_dir = os.path.abspath(os.path.join(run_dir, os.pardir))
    else:
        iteration_dir = os.path.join(run_dir, iteration_name)
    if not os.path.exists(iteration_dir):
        raise RuntimeError(f"Iteration folder not found: {iteration_dir}")
    return run_dir, iteration_dir


def load_baseline(run_dir: str) -> float:
    baseline_dir = prepare_result_folder(run_dir, "greedy_baseline")
    metrics = load_or_run_greedy(run_dir, baseline_dir)
    baseline = metrics.get("phi", metrics.get("greedy_phi"))
    if baseline is None:
        raise RuntimeError(f"Greedy baseline not found for: {run_dir}")
    return float(baseline)


def prepare_series(run_dir: str, iteration_dir: str, window: int) -> Tuple[List[float], List[float], float]:
    phi_series = collect_rl_series(iteration_dir, METRIC_PHI)
    time_map = load_time_map(iteration_dir)
    strict_points = strict_episode_indices(run_dir, len(phi_series))
    times = map_times(time_map, strict_points)
    if not times:
        raise RuntimeError(f"No matching episode times found for: {iteration_dir}")
    min_len = min(len(phi_series), len(times))
    phi_series = phi_series[:min_len]
    times = times[:min_len]
    averaged_phi, averaged_times = block_average(phi_series, times, window)
    baseline = load_baseline(run_dir)
    return averaged_times, averaged_phi, baseline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two runs: Phi vs elapsed time with greedy baselines.",
    )
    parser.add_argument("run_a", help="Path to run A folder (contains iteration0).")
    parser.add_argument("run_b", help="Path to run B folder (contains iteration0).")
    parser.add_argument("--iteration", default="iteration0", help="Iteration folder name (default: iteration0).")
    parser.add_argument("--window", type=int, default=1, help="Averaging window (default: 1).")
    parser.add_argument("--label-a", default=None, help="Legend label for run A.")
    parser.add_argument("--label-b", default=None, help="Legend label for run B.")
    parser.add_argument(
        "--output",
        default=None,
        help="Output image path (default: ./phi_vs_greedy_time_compare.png).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_a, iter_a = resolve_run_and_iteration(args.run_a, args.iteration)
    run_b, iter_b = resolve_run_and_iteration(args.run_b, args.iteration)

    window = max(1, int(args.window))

    times_a, phi_a, baseline_a = prepare_series(run_a, iter_a, window)
    times_b, phi_b, baseline_b = prepare_series(run_b, iter_b, window)

    label_a = args.label_a or os.path.basename(run_a)
    label_b = args.label_b or os.path.basename(run_b)

    output_path = args.output
    if output_path is None:
        output_path = os.path.join(os.getcwd(), "tmp.png")
    output_path = os.path.abspath(output_path)

    plt.figure(figsize=(10, 6))
    ax = plt.gca()

    ax.plot(times_a, phi_a, label=f"Phi RL ({label_a})", color="tab:blue", linewidth=2)
    ax.plot(times_b, phi_b, label=f"Phi RL ({label_b})", color="tab:green", linewidth=2)

    ax.plot([times_a[0], times_a[-1]], [baseline_a, baseline_a],
            label=f"Phi Greedy ({label_a})", color="tab:blue", linestyle="--", alpha=0.6)
    ax.plot([times_b[0], times_b[-1]], [baseline_b, baseline_b],
            label=f"Phi Greedy ({label_b})", color="tab:green", linestyle="--", alpha=0.6)

    ax.set_xlabel("Elapsed time, sec", fontsize=14)
    ax.set_ylabel("Phi", fontsize=14)
    ax.grid(True, alpha=0.3)

    max_time = max(times_a[-1], times_b[-1])
    ax.set_xlim(0.0, max_time)

    ax.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path)

    print(f"Saved comparison plot to: {output_path}")


if __name__ == "__main__":
    main()
