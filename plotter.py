"""Строит график целевой функции φ (нормированной) по эпизодам и сравнивает её с жадным алгоритмом."""

import argparse
import json
import os
from datetime import datetime
from glob import glob
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cfn_stand.config import Config
from cfn_stand.history import HistoryTracker
from cfn_stand.logger import init_logger
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.resource_manager import ResourceManager
from cfn_stand.data_structures.inputs import InputData
from cfn_stand.data_structures.tasks import Tasks
from cfn_stand.data_structures.topology import Topology
from cfn_stand.import_utils import dynamic_import, dynamic_import_function

GREEDY_CLASS = "cfn_stand.algorithm.greedy_run.GreedyAlgorithm"
METRIC_PHI = "phi"
METRIC_PENALTY = "penalty"
METRIC_PENALTY_UNSCALED = "penalty_unscaled"
METRIC_PATTERNS = {
    METRIC_PHI: "phi_values",
    METRIC_PENALTY: "penalties",
    METRIC_PENALTY_UNSCALED: "penalties_unscaled",
}
TOPOLOGY_NAME = "Сorner (new)"
TASKS_COUNT = 1541


def _is_sl_validation_series(iteration_dir: str) -> bool:
    return os.path.exists(os.path.join(iteration_dir, "sl_validation_history.json"))

def _is_strict_eval_series(iteration_dir: str) -> bool:
    """Detect if RL series comes from strict/full-eval checkpoints."""
    if _is_sl_validation_series(iteration_dir):
        return True

    run_dir = os.path.abspath(os.path.join(iteration_dir, os.pardir))
    cfg_path = os.path.join(run_dir, "config.yaml")
    if os.path.exists(cfg_path):
        try:
            Config.load_config(run_dir)
            cfg = Config.config()
            if cfg and getattr(cfg, "mate", None):
                mate_cfg = cfg.mate
                if bool(getattr(mate_cfg, "detailed_mode", False)):
                    return True
                if int(getattr(mate_cfg, "strict_test_period", 0) or 0) > 0:
                    return True
        except Exception:
            pass

    # Fallback heuristic (legacy)
    return bool(glob(os.path.join(iteration_dir, "train_phi_mean_*-*.json")))


def _collect_from_cached(iteration_dir: str) -> Optional[List[float]]:
    cached_path = os.path.join(iteration_dir, "episode_phi.json")
    if not os.path.exists(cached_path):
        return None

    try:
        with open(cached_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError, ValueError):
        print(f"[WARN] Corrupted cache file, ignoring: {cached_path}")
        return None

    if isinstance(data, dict):
        values = data.get("rl_phi")
        if isinstance(values, list):
            return [float(v) for v in values]
    return None


def _load_sl_validation_history(iteration_dir: str) -> Optional[list[dict]]:
    path = os.path.join(iteration_dir, "sl_validation_history.json")
    if not os.path.exists(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError, ValueError):
        print(f"[WARN] Corrupted SL validation history, ignoring: {path}")
        return None

    if isinstance(data, list):
        return data
    return None


def _load_sl_best_validation(iteration_dir: str) -> Optional[dict]:
    path = os.path.join(iteration_dir, "sl_best_validation.json")
    if not os.path.exists(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError, ValueError):
        print(f"[WARN] Corrupted SL best validation, ignoring: {path}")
        return None

    if isinstance(data, dict):
        return data
    return None


def _load_sl_training_history(iteration_dir: str) -> Optional[list[dict]]:
    path = os.path.join(iteration_dir, "sl_training_history.json")
    if not os.path.exists(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError, ValueError):
        print(f"[WARN] Corrupted SL training history, ignoring: {path}")
        return None

    if isinstance(data, list):
        return data
    return None


def _mean_suite_metric(record: dict, metric_key: str) -> Optional[float]:
    suites = record.get("suites", [])
    if not isinstance(suites, list) or not suites:
        return None

    values: List[float] = []
    for suite in suites:
        metrics = suite.get("metrics", {})
        value = metrics.get(metric_key)
        if isinstance(value, list):
            if not value:
                continue
            value = value[-1]
        if value is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue

    if not values:
        return None
    return float(sum(values) / len(values))


def collect_sl_series(iteration_dir: str, metric_key: str) -> Optional[List[float]]:
    history = _load_sl_validation_history(iteration_dir)
    if not history:
        return None

    values: List[float] = []
    for record in history:
        if metric_key == METRIC_PHI:
            value = _mean_suite_metric(record, "phi")
        elif metric_key == METRIC_PENALTY:
            value = _mean_suite_metric(record, "penalties")
        elif metric_key == METRIC_PENALTY_UNSCALED:
            value = _mean_suite_metric(record, "penalties_unscaled")
        else:
            value = None

        if value is None:
            continue
        values.append(float(value))

    if values:
        return values
    return None


def _sl_checkpoint_label(record: dict) -> str:
    stage = str(record.get("stage", "?"))
    epoch = int(record.get("epoch", 0))
    if stage == "bc":
        return f"bc:{epoch}"
    if stage.startswith("dagger_"):
        suffix = stage.split("_", 1)[-1]
        return f"d{suffix}:{epoch}"
    return f"{stage}:{epoch}"


def _find_sl_record_index(history: list[dict], target_record: dict) -> Optional[int]:
    target_stage = str(target_record.get("stage", ""))
    try:
        target_epoch = int(target_record.get("epoch", 0))
    except (TypeError, ValueError):
        return None

    for idx, record in enumerate(history, start=1):
        if str(record.get("stage", "")) == target_stage and int(record.get("epoch", 0)) == target_epoch:
            return idx
    return None


def _find_matching_sl_step(history: list[dict], target_record: dict) -> Optional[int]:
    target_stage = str(target_record.get("stage", ""))
    try:
        target_epoch = int(target_record.get("epoch", 0))
    except (TypeError, ValueError):
        return None

    for idx, record in enumerate(history, start=1):
        if str(record.get("stage", "")) == target_stage and int(record.get("epoch", 0)) == target_epoch:
            return idx
    return None


def _apply_sl_axis_format(ax, iteration_dir: str, x_values: List[int], average_window: int) -> None:
    history = _load_sl_validation_history(iteration_dir)
    if not history or not x_values:
        return

    stage_boundaries: List[int] = []
    previous_stage = None
    for idx, record in enumerate(history, start=1):
        stage = str(record.get("stage", ""))
        if previous_stage is not None and stage != previous_stage:
            stage_boundaries.append(idx - 0.5)
        previous_stage = stage

    for boundary in stage_boundaries:
        ax.axvline(boundary, color="gray", linestyle=":", linewidth=1.2, alpha=0.55, zorder=0)

    if average_window == 1 and len(history) <= 20:
        tick_positions = list(range(1, len(history) + 1))
        tick_labels = [_sl_checkpoint_label(record) for record in history]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=35, ha="right")


def _apply_sl_training_axis_format(ax, history: list[dict], average_window: int) -> None:
    if not history:
        return

    stage_boundaries: List[int] = []
    previous_stage = None
    for idx, record in enumerate(history, start=1):
        stage = str(record.get("stage", ""))
        if previous_stage is not None and stage != previous_stage:
            stage_boundaries.append(idx - 0.5)
        previous_stage = stage

    for boundary in stage_boundaries:
        ax.axvline(boundary, color="gray", linestyle=":", linewidth=1.2, alpha=0.55, zorder=0)

    if average_window == 1 and len(history) <= 20:
        tick_positions = list(range(1, len(history) + 1))
        tick_labels = [_sl_checkpoint_label(record) for record in history]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=35, ha="right")


def _extract_last(value) -> float:
    if isinstance(value, list) and value:
        return float(value[-1])
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


EXTRACTORS = {
    METRIC_PHI: _extract_last,
    METRIC_PENALTY: _extract_last,
    METRIC_PENALTY_UNSCALED: _extract_last,
}


def _extract_episode_start(path: str) -> int:
    name = os.path.splitext(os.path.basename(path))[0]
    try:
        start_token = name.split("_")[-1].split("-")[0]
        return int(start_token)
    except (ValueError, IndexError):
        return 0


def collect_rl_series(iteration_dir: str, metric_key: str) -> List[float]:
    sl_values = collect_sl_series(iteration_dir, metric_key)
    if sl_values is not None:
        return sl_values

    if metric_key == METRIC_PHI:
        cached_values = _collect_from_cached(iteration_dir)
        if cached_values is not None:
            return cached_values

    pattern = METRIC_PATTERNS.get(metric_key)
    extractor = EXTRACTORS.get(metric_key)
    if not pattern or not extractor:
        raise RuntimeError(f"Unknown metric key: {metric_key}")

    if metric_key == METRIC_PENALTY:
        # Avoid matching penalties_unscaled_* when collecting scaled penalties.
        glob_pattern = "penalties_[0-9]*-*.json"
    else:
        glob_pattern = f"{pattern}_*-*.json"

    metric_files = sorted(
        glob(os.path.join(iteration_dir, glob_pattern)),
        key=_extract_episode_start,
    )
    if not metric_files:
        raise RuntimeError(f"No files found for metric '{metric_key}' in {iteration_dir}.")

    values: List[float] = []
    skipped = 0
    for file_path in metric_files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                block = json.load(f)
        except (json.JSONDecodeError, OSError, ValueError):
            print(f"[WARN] Corrupted metric file, skipping: {file_path}")
            skipped += 1
            continue
        for episode_value in block:
            values.append(extractor(episode_value))

    if values:
        return values

    raise RuntimeError(
        f"Failed to collect metric '{metric_key}' in folder: {iteration_dir}. "
        f"Skipped {skipped} corrupted files."
    )


def collect_rl_metric(iteration_dir: str) -> List[float]:
    return collect_rl_series(iteration_dir, METRIC_PHI)


def block_average(values: List[float], window: int) -> tuple[List[float], List[int]]:
    if window <= 1:
        episodes = list(range(1, len(values) + 1))
        return values, episodes

    averaged: List[float] = []
    episodes: List[int] = []
    for start in range(0, len(values), window):
        end = min(start + window, len(values))
        block = values[start:end]
        averaged.append(sum(block) / len(block))
        episodes.append(end)
    return averaged, episodes


def compute_ylim(values: List[float], baseline: Optional[float], upper_override: Optional[float]) -> tuple[float, float]:
    combined = list(values)
    if baseline is not None:
        combined.append(baseline)

    if not combined:
        upper = upper_override if upper_override is not None else 1.0
        return 0.0, upper

    y_min = min(combined)
    y_max = max(combined)
    if y_min == y_max:
        span = abs(y_max) if y_max != 0 else 1.0
        pad = 0.1 * span
        upper = y_max + pad
        if upper_override is not None:
            upper = upper_override
        return max(0.0, y_min - pad), upper

    pad = 0.05 * (y_max - y_min)
    lower = max(0.0, y_min - pad)
    upper = y_max + pad
    if upper_override is not None:
        upper = upper_override
    return lower, upper


def load_plot_config(experiment_folder: str, results_dir: str):
    """Load config from results_dir or experiment_folder. Returns config or None."""
    run_dir = os.path.abspath(results_dir)
    if os.path.exists(os.path.join(run_dir, "config.yaml")):
        Config.load_config(run_dir)
    else:
        Config.load_config(experiment_folder)
    return Config.config()


def compute_cost_series(phi_series: List[float], penalty_scaled: List[float], config) -> List[float]:
    if config is None:
        return list(phi_series)
    phi_calc = getattr(config, "phi_calculator", None)
    if phi_calc is None:
        return list(phi_series)
    penalty_mode = getattr(phi_calc, "penalty_calculation", "")
    if str(penalty_mode) != "phi":
        return list(phi_series)
    return [phi - pen for phi, pen in zip(phi_series, penalty_scaled)]


def trim_to_min_length(*series: List[float]) -> List[List[float]]:
    min_len = min(len(s) for s in series if s is not None)
    return [s[:min_len] for s in series]


def warn_length_mismatch(label_a: str, series_a: List[float],
                         label_b: str, series_b: List[float],
                         context: str) -> None:
    if series_a is None or series_b is None:
        return
    if len(series_a) != len(series_b):
        print(
            f"[WARN] {context}: {label_a} length {len(series_a)} != {label_b} length {len(series_b)}. "
            f"Will use the minimum length."
        )


def prepare_result_folder(base_dir: str, suffix: str) -> str:
    folder = os.path.join(base_dir, suffix)
    os.makedirs(folder, exist_ok=True)
    return folder


def _resolve_input_dir(experiment_folder: str, baseline_dir: str) -> str:
    """Prefer the run folder (parent of baseline_dir) if it contains copied inputs.
    This keeps greedy baseline consistent with the exact config/data used in training.
    """
    run_dir = os.path.abspath(os.path.join(baseline_dir, os.pardir))
    required = ("config.yaml", "tasks.json", "topology.gml")
    if all(os.path.exists(os.path.join(run_dir, name)) for name in required):
        return run_dir
    return experiment_folder


def _resolve_task_file(experiment_folder: str, results_dir: str, task_file: str) -> str:
    candidates = []
    if os.path.isabs(task_file):
        candidates.append(task_file)
    else:
        candidates.append(os.path.join(experiment_folder, task_file))
        candidates.append(os.path.join(results_dir, task_file))
        candidates.append(os.path.abspath(task_file))

    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    raise FileNotFoundError(f"Validation task file not found: {task_file}")


def _suite_cache_name(task_file_path: str) -> str:
    base = os.path.basename(task_file_path)
    stem = os.path.splitext(base)[0]
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem)
    return safe


def run_greedy_baseline(experiment_folder: str, baseline_dir: str) -> dict[str, float]:
    """Запускаем жадный алгоритм и сохраняем метрики для сравнения по φ."""
    input_dir = _resolve_input_dir(experiment_folder, baseline_dir)

    def _init_from_dir(selected_dir: str):
        Config.load_config(selected_dir)
        cfg = Config.config()
        assert cfg is not None, f"Failed to load config from {selected_dir}"
        log_path_local = os.path.join(baseline_dir, os.path.basename(cfg.log_path))
        phi_func_local = dynamic_import_function(cfg.phi)
        path_calculator_local = dynamic_import(cfg.path_calculator)
        resource_manager_local = ResourceManager(
            path_calculator_local,
            max_part_estimation_steps=cfg.mate.max_part_estimation_steps,
        )
        input_data_local = InputData(selected_dir)
        topology_local = input_data_local.topology.get()
        tasks_local = input_data_local.tasks.get_all()
        return cfg, log_path_local, phi_func_local, path_calculator_local, resource_manager_local, topology_local, tasks_local

    try:
        config, log_path, phi_func, path_calculator, resource_manager, topology, tasks = _init_from_dir(input_dir)
    except Exception:
        if os.path.abspath(input_dir) != os.path.abspath(experiment_folder):
            config, log_path, phi_func, path_calculator, resource_manager, topology, tasks = _init_from_dir(
                experiment_folder
            )
        else:
            raise

    resource_manager.initialize_topology(topology)
    PhiCalculator.init_from_config()
    PhiCalculator.init_input_data_values([t.start_time for t in tasks], len(topology.nodes()))

    HistoryTracker.set_result_folder(baseline_dir)
    PhiCalculator.set_plot_folder(baseline_dir)
    assert config is not None, "Config must be loaded before running greedy baseline"
    init_logger(log_path, config.log_level, ["matplotlib"])

    greedy_algo = dynamic_import(
        GREEDY_CLASS,
        resource_manager=resource_manager,
        phi_func=phi_func,
        experiment_dir=baseline_dir,
        model_dir=None,
    )
    greedy_algo.step(topology, tasks, iteration_num=0)

    greedy_penalty = getattr(greedy_algo, "episode_penalty", 0.0)
    greedy_phi = getattr(greedy_algo, "final_phi", None)
    if greedy_phi is None and getattr(greedy_algo, "phi_history", None):
        greedy_phi = greedy_algo.phi_history[-1]

    if config.mate.phi_final_interval == "last_finish":
        last_time = resource_manager.get_last_event_time()
    elif config.mate.phi_final_interval == "last_finish_or_spawn":
        last_time = max(resource_manager.get_last_event_time(), resource_manager.latest_task_spawn)
    else:
        last_time = resource_manager.latest_task_deadline

    resource_manager.perform_events(last_time + 1)
    penalty = resource_manager.penalty_history.penalty_sum(0, last_time)
    phi_value = phi_func(resource_manager.resource_history, resource_manager.penalty_history, 0, last_time)

    metrics_path = os.path.join(baseline_dir, "baseline_metrics.json")
    metrics_payload = {
        "phi": float(phi_value),
        "greedy_phi": float(greedy_phi) if greedy_phi is not None else float(phi_value),
        "penalty": float(penalty),
        "greedy_penalty": float(greedy_penalty),
        "computed_at": datetime.now().isoformat(),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)
    return metrics_payload


def run_greedy_baseline_for_tasks(
    experiment_folder: str,
    results_dir: str,
    baseline_dir: str,
    task_file: str,
) -> dict[str, float]:
    input_dir = _resolve_input_dir(experiment_folder, baseline_dir)
    resolved_task_file = _resolve_task_file(experiment_folder, results_dir, task_file)
    suite_name = _suite_cache_name(resolved_task_file)
    suite_dir = os.path.join(baseline_dir, suite_name)
    os.makedirs(suite_dir, exist_ok=True)

    def _init_from_dir(selected_dir: str):
        Config.load_config(selected_dir)
        cfg = Config.config()
        assert cfg is not None, f"Failed to load config from {selected_dir}"
        log_path_local = os.path.join(suite_dir, os.path.basename(cfg.log_path))
        phi_func_local = dynamic_import_function(cfg.phi)
        path_calculator_local = dynamic_import(cfg.path_calculator)
        resource_manager_local = ResourceManager(
            path_calculator_local,
            max_part_estimation_steps=cfg.mate.max_part_estimation_steps,
        )
        topology_local = Topology(os.path.join(selected_dir, "topology.gml")).get()
        tasks_local = Tasks(resolved_task_file).get_all()
        return cfg, log_path_local, phi_func_local, resource_manager_local, topology_local, tasks_local

    try:
        config, log_path, phi_func, resource_manager, topology, tasks = _init_from_dir(input_dir)
    except Exception:
        if os.path.abspath(input_dir) != os.path.abspath(experiment_folder):
            config, log_path, phi_func, resource_manager, topology, tasks = _init_from_dir(experiment_folder)
        else:
            raise

    resource_manager.initialize_topology(topology)
    PhiCalculator.init_from_config()
    PhiCalculator.init_input_data_values([t.start_time for t in tasks], len(topology.nodes()))

    HistoryTracker.set_result_folder(suite_dir)
    PhiCalculator.set_plot_folder(suite_dir)
    assert config is not None, "Config must be loaded before running greedy baseline"
    init_logger(log_path, config.log_level, ["matplotlib"])

    greedy_algo = dynamic_import(
        GREEDY_CLASS,
        resource_manager=resource_manager,
        phi_func=phi_func,
        experiment_dir=suite_dir,
        model_dir=None,
    )
    greedy_algo.step(topology, tasks, iteration_num=0)

    greedy_penalty = getattr(greedy_algo, "episode_penalty", 0.0)
    greedy_phi = getattr(greedy_algo, "final_phi", None)
    if greedy_phi is None and getattr(greedy_algo, "phi_history", None):
        greedy_phi = greedy_algo.phi_history[-1]

    if config.mate.phi_final_interval == "last_finish":
        last_time = resource_manager.get_last_event_time()
    elif config.mate.phi_final_interval == "last_finish_or_spawn":
        last_time = max(resource_manager.get_last_event_time(), resource_manager.latest_task_spawn)
    else:
        last_time = resource_manager.latest_task_deadline

    resource_manager.perform_events(last_time + 1)
    penalty = resource_manager.penalty_history.penalty_sum(0, last_time)
    phi_value = phi_func(resource_manager.resource_history, resource_manager.penalty_history, 0, last_time)

    metrics_payload = {
        "task_file": resolved_task_file,
        "phi": float(phi_value),
        "greedy_phi": float(greedy_phi) if greedy_phi is not None else float(phi_value),
        "penalty": float(penalty),
        "greedy_penalty": float(greedy_penalty),
        "computed_at": datetime.now().isoformat(),
    }

    with open(os.path.join(suite_dir, "baseline_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    return metrics_payload


def load_or_run_sl_validation_greedy(
    experiment_folder: str,
    baseline_dir: str,
    results_dir: str,
) -> Optional[dict[str, float]]:
    run_dir = os.path.abspath(results_dir)
    load_plot_config(experiment_folder, run_dir)
    cfg = Config.config()
    if cfg is None or getattr(cfg, "sl", None) is None:
        return None

    task_files = list(getattr(cfg.sl, "validation_task_files", []) or [])
    if not task_files:
        return None

    aggregate_path = os.path.join(baseline_dir, "validation_baseline_metrics.json")
    if os.path.exists(aggregate_path):
        try:
            with open(aggregate_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "greedy_phi" in data:
                data["phi"] = float(data.get("phi", data["greedy_phi"]))
                data["greedy_phi"] = float(data["greedy_phi"])
                data["penalty"] = float(data.get("penalty", data.get("greedy_penalty", 0.0)))
                data["greedy_penalty"] = float(data.get("greedy_penalty", 0.0))
                print(f"[INFO] Loaded existing SL validation greedy baseline from: {aggregate_path}")
                return data
        except (json.JSONDecodeError, OSError, ValueError):
            print(f"[WARN] Corrupted SL validation baseline file, recomputing: {aggregate_path}")

    suite_metrics = []
    for task_file in task_files:
        try:
            suite_metrics.append(run_greedy_baseline_for_tasks(experiment_folder, results_dir, baseline_dir, task_file))
        except Exception as exc:
            print(f"[WARN] Failed to compute greedy baseline for {task_file}: {exc}")

    if not suite_metrics:
        return None

    aggregate = {
        "phi": float(sum(m["phi"] for m in suite_metrics) / len(suite_metrics)),
        "greedy_phi": float(sum(m["greedy_phi"] for m in suite_metrics) / len(suite_metrics)),
        "penalty": float(sum(m["penalty"] for m in suite_metrics) / len(suite_metrics)),
        "greedy_penalty": float(sum(m["greedy_penalty"] for m in suite_metrics) / len(suite_metrics)),
        "computed_at": datetime.now().isoformat(),
        "suites": suite_metrics,
    }

    with open(aggregate_path, "w", encoding="utf-8") as f:
        json.dump(aggregate, f, ensure_ascii=False, indent=2)

    return aggregate


def load_or_run_greedy(experiment_folder: str, baseline_dir: str, results_dir: str | None = None) -> dict[str, float]:
    """Читаем сохранённые метрики Greedy или пересчитываем их.
    
    Checks multiple locations for existing baseline:
    1. baseline_dir/baseline_metrics.json (primary location)
    2. results_dir/greedy_baseline/baseline_metrics.json (if results_dir provided)
    3. results_dir parent's greedy_baseline/baseline_metrics.json (for iteration subdirs)
    """
    # List of paths to check for existing baseline
    paths_to_check = [os.path.join(baseline_dir, "baseline_metrics.json")]
    
    if results_dir:
        # Check in results_dir's greedy_baseline folder
        alt_path = os.path.join(results_dir, "greedy_baseline", "baseline_metrics.json")
        if alt_path not in paths_to_check:
            paths_to_check.append(alt_path)
    
    for metrics_path in paths_to_check:
        if os.path.exists(metrics_path):
            try:
                with open(metrics_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if "greedy_phi" in data:
                    data["phi"] = float(data.get("phi", data["greedy_phi"]))
                    data["greedy_phi"] = float(data["greedy_phi"])
                    data["penalty"] = float(data.get("penalty", data.get("greedy_penalty", 0.0)))
                    data["greedy_penalty"] = float(data.get("greedy_penalty", 0.0))
                    print(f"[INFO] Loaded existing greedy baseline from: {metrics_path}")
                    return data
            except (json.JSONDecodeError, OSError, ValueError):
                # Corrupted/empty file, try next path.
                print(f"[WARN] Corrupted baseline file, skipping: {metrics_path}")
                continue
    
    print(f"[INFO] Computing greedy baseline in: {baseline_dir}")
    return run_greedy_baseline(experiment_folder, baseline_dir)


def load_or_run_plot_baseline(
    experiment_folder: str,
    baseline_dir: str,
    results_dir: str,
    iteration_dir: str,
) -> dict[str, float]:
    if _is_sl_validation_series(iteration_dir):
        sl_validation_baseline = load_or_run_sl_validation_greedy(experiment_folder, baseline_dir, results_dir)
        if sl_validation_baseline is not None:
            return sl_validation_baseline
    return load_or_run_greedy(experiment_folder, baseline_dir, results_dir)


def find_latest_run(experiment_folder: str) -> str:
    """Находим наиболее свежую папку с результатами обучения."""
    candidates = []
    for entry in os.listdir(experiment_folder):
        full_path = os.path.join(experiment_folder, entry)
        if not os.path.isdir(full_path):
            continue
        if not os.path.exists(os.path.join(full_path, "iteration0")):
            continue
        candidates.append(full_path)
    if not candidates:
        raise RuntimeError(
            "Не удалось найти папку с результатами. Запустите обучение или укажите путь явно флагом --results-dir."
        )
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


def build_plot(
    experiment_folder: str,
    results_dir: str,
    iteration: str,
    output_path: str,
    average_window: int,
    upper_override: Optional[float],
    title: Optional[str] = None,
) -> str:
    metric_values = collect_rl_metric(iteration)
    if not metric_values:
        raise RuntimeError(f"No metric values found in {iteration}. Check that training produced phi_values_*.json files.")
    
    raw_episodes = list(range(1, len(metric_values) + 1))
    averaged_values, averaged_episodes = block_average(metric_values, average_window)

    # Use single greedy baseline directory to avoid duplication
    baseline_dir = prepare_result_folder(results_dir, "greedy_baseline")
    baseline_metrics = load_or_run_plot_baseline(experiment_folder, baseline_dir, results_dir, iteration)
    baseline_phi = baseline_metrics.get("phi", baseline_metrics.get("greedy_phi"))
    if baseline_phi is None:
        raise RuntimeError("Не удалось получить φ жадного алгоритма")
    baseline_phi = float(baseline_phi)

    plt.figure(figsize=(10, 6))
    ax = plt.gca()

    strict_mode = _is_strict_eval_series(iteration)
    sl_mode = _is_sl_validation_series(iteration)
    if average_window > 1:
        if sl_mode:
            rl_label = f"φ SL (validation, усреднение по {average_window} чекп.)"
        else:
            rl_label = f"φ RL ({'strict, ' if strict_mode else ''}усреднение по {average_window} эп.)"
    else:
        if sl_mode:
            rl_label = "φ SL (validation)"
        else:
            rl_label = "φ RL (strict)" if strict_mode else "φ RL"
    
    ax.plot(averaged_episodes, averaged_values, label=rl_label, color="tab:blue", linewidth=2)

    if sl_mode:
        sl_history = _load_sl_validation_history(iteration) or []
        best_record = _load_sl_best_validation(iteration)
        best_x = _find_sl_record_index(sl_history, best_record) if best_record is not None else None
        if best_record is not None and best_x is not None:
            best_y = best_record.get("mean_score")
            try:
                best_y = float(best_y)
                ax.scatter(
                    [best_x],
                    [best_y],
                    color="tab:green",
                    s=80,
                    zorder=5,
                    label="Best SL checkpoint",
                )
            except (TypeError, ValueError):
                pass

    # Single greedy baseline line
    ax.axhline(y=baseline_phi, label="φ Greedy", color="tab:orange", linestyle="--", linewidth=2.0)

    if sl_mode:
        ax.set_xlabel("Номер validation checkpoint", fontsize=18)
    elif _is_strict_eval_series(iteration):
        ax.set_xlabel("Номер строгой валидации", fontsize=18)
    else:
        ax.set_xlabel("Эпизод обучения", fontsize=18)
    ax.set_ylabel("Целевая функция φ", fontsize=18)
    title_text = f"{TOPOLOGY_NAME}, {TASKS_COUNT} работ" if title is None else title
    ax.set_title(title_text, fontsize=18)
    ax.grid(True, alpha=0.3)

    if raw_episodes:
        if len(raw_episodes) == 1:
            ax.set_xlim(0.5, 1.5)
        else:
            ax.set_xlim(1, raw_episodes[-1])
            if sl_mode:
                _apply_sl_axis_format(ax, iteration, raw_episodes, average_window)

    values_for_ylim = list(metric_values)
    values_for_ylim.append(baseline_phi)
    y_lower, y_upper = compute_ylim(values_for_ylim, None, upper_override)
    ax.set_ylim(y_lower, y_upper)
    ax.legend(fontsize=18)
    ax.tick_params(axis="both", labelsize=14)
    plt.tight_layout()

    plt.savefig(output_path)
    legacy_output = os.path.join(results_dir, "phi_vs_greedy.png")
    if os.path.abspath(output_path) != os.path.abspath(legacy_output):
        plt.savefig(legacy_output)
    plt.close()  # Close figure to free memory and avoid interference with next plot
    return output_path


def build_cost_penalty_plot(
    experiment_folder: str,
    results_dir: str,
    iteration: str,
    output_path: str,
    average_window: int,
    title: Optional[str] = None,
) -> str:
    config = load_plot_config(experiment_folder, results_dir)
    mate_cfg = getattr(config, "mate", None) if config else None
    scaling = float(getattr(mate_cfg, "penalty_scaling", 1.0)) if mate_cfg else 1.0

    phi_series = collect_rl_series(iteration, METRIC_PHI)
    penalty_scaled_series = None
    penalty_label = "Penalty (scaled)"

    try:
        penalty_unscaled = collect_rl_series(iteration, METRIC_PENALTY_UNSCALED)
        penalty_scaled_series = [p * scaling for p in penalty_unscaled]
        # Compare with scaled series (if exists) to detect mixed/legacy logs.
        try:
            penalty_scaled_raw = collect_rl_series(iteration, METRIC_PENALTY)
            warn_length_mismatch(
                "penalties", penalty_scaled_raw,
                "penalties_unscaled", penalty_unscaled,
                "Penalty series mismatch (legacy logs?)"
            )
        except Exception:
            pass
    except Exception:
        penalty_scaled_series = collect_rl_series(iteration, METRIC_PENALTY)

    warn_length_mismatch("phi_values", phi_series, "penalties_scaled", penalty_scaled_series,
                         "Cost/penalty plot")
    phi_series, penalty_scaled_series = trim_to_min_length(phi_series, penalty_scaled_series)
    if not phi_series:
        raise RuntimeError("Empty RL series for cost/penalty plot.")

    cost_series = compute_cost_series(phi_series, penalty_scaled_series, config)

    averaged_cost, averaged_episodes = block_average(cost_series, average_window)
    averaged_penalty, _ = block_average(penalty_scaled_series, average_window)
    raw_episodes = list(range(1, len(cost_series) + 1))

    baseline_dir = prepare_result_folder(results_dir, "greedy_baseline")
    baseline_metrics = load_or_run_plot_baseline(experiment_folder, baseline_dir, results_dir, iteration)
    baseline_phi = float(baseline_metrics.get("phi", baseline_metrics.get("greedy_phi", 0.0)))
    baseline_penalty = float(baseline_metrics.get("penalty", baseline_metrics.get("greedy_penalty", 0.0)))
    baseline_penalty_scaled = baseline_penalty * scaling
    baseline_cost = compute_cost_series([baseline_phi], [baseline_penalty_scaled], config)[0]
    baseline_penalty_plot = baseline_penalty_scaled

    fig, ax_cost = plt.subplots(figsize=(10, 6))
    ax_pen = ax_cost.twinx()

    strict_mode = _is_strict_eval_series(iteration)
    sl_mode = _is_sl_validation_series(iteration)
    if sl_mode:
        x_label = "Validation checkpoint"
    else:
        x_label = "Strict evaluation index" if strict_mode else "Training episode"

    ax_cost.plot(averaged_episodes, averaged_cost, label="Cost SL" if sl_mode else "Cost RL", color="tab:blue", linewidth=2)
    ax_cost.plot([raw_episodes[0], raw_episodes[-1]], [baseline_cost, baseline_cost],
                 label="Cost Greedy", color="tab:orange", linestyle="--")

    ax_pen.plot(averaged_episodes, averaged_penalty, label=f"{penalty_label} SL" if sl_mode else f"{penalty_label} RL",
                color="tab:red", linewidth=2)
    ax_pen.plot([raw_episodes[0], raw_episodes[-1]], [baseline_penalty_plot, baseline_penalty_plot],
                label=f"{penalty_label} Greedy", color="tab:purple", linestyle="--")

    title_text = f"{TOPOLOGY_NAME}, {TASKS_COUNT} работ" if title is None else title
    ax_cost.set_title(title_text, fontsize=16)
    ax_cost.set_xlabel(x_label, fontsize=16)
    ax_cost.set_ylabel("Cost", fontsize=16)
    ax_pen.set_ylabel("Penalty", fontsize=16)
    ax_cost.grid(True, alpha=0.3)

    if raw_episodes:
        if len(raw_episodes) == 1:
            ax_cost.set_xlim(0.5, 1.5)
        else:
            ax_cost.set_xlim(1, raw_episodes[-1])
            if sl_mode:
                _apply_sl_axis_format(ax_cost, iteration, raw_episodes, average_window)

    y_cost_min, y_cost_max = compute_ylim(cost_series, baseline_cost, None)
    ax_cost.set_ylim(y_cost_min, y_cost_max)
    y_pen_min, y_pen_max = compute_ylim(penalty_scaled_series, baseline_penalty_plot, None)
    ax_pen.set_ylim(y_pen_min, y_pen_max)

    lines1, labels1 = ax_cost.get_legend_handles_labels()
    lines2, labels2 = ax_pen.get_legend_handles_labels()
    ax_cost.legend(lines1 + lines2, labels1 + labels2, fontsize=12, loc="best")
    ax_cost.tick_params(axis="both", labelsize=12)
    ax_pen.tick_params(axis="y", labelsize=12)

    plt.tight_layout()
    plt.savefig(output_path)
    legacy_output = os.path.join(results_dir, "cost_penalty_vs_greedy.png")
    if os.path.abspath(output_path) != os.path.abspath(legacy_output):
        plt.savefig(legacy_output)
    plt.close()  # Close figure to free memory
    return output_path


def build_sl_imitation_loss_plot(
    results_dir: str,
    iteration_dir: str,
    output_path: str,
    average_window: int,
    title: Optional[str] = None,
) -> Optional[str]:
    training_history = _load_sl_training_history(iteration_dir)
    validation_history = _load_sl_validation_history(iteration_dir)
    if not training_history:
        return None

    train_x = list(range(1, len(training_history) + 1))
    train_total_loss = [float(record.get("total_loss", 0.0)) for record in training_history]

    validation_x: List[int] = []
    validation_total_loss: List[float] = []
    if validation_history:
        for record in validation_history:
            step_index = _find_matching_sl_step(training_history, record)
            if step_index is None:
                continue
            suites = record.get("suites", [])
            if not isinstance(suites, list) or not suites:
                continue

            losses: List[float] = []
            for suite in suites:
                imitation = suite.get("imitation", {})
                value = imitation.get("total_loss")
                if value is None:
                    continue
                try:
                    losses.append(float(value))
                except (TypeError, ValueError):
                    continue

            if not losses:
                continue

            validation_x.append(step_index)
            validation_total_loss.append(float(sum(losses) / len(losses)))

    if not train_total_loss and not validation_total_loss:
        return None

    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    ax.plot(train_x, train_total_loss, label="Train imitation total loss", color="tab:blue", linewidth=2)

    if validation_x and validation_total_loss:
        ax.plot(
            validation_x,
            validation_total_loss,
            label="Validation imitation total loss",
            color="tab:green",
            linewidth=2,
            marker="o",
            markersize=5,
        )

    ax.set_xlabel("Номер training checkpoint", fontsize=18)
    ax.set_ylabel("Imitation total loss", fontsize=18)
    title_text = f"{TOPOLOGY_NAME}, {TASKS_COUNT} работ" if title is None else title
    ax.set_title(f"{title_text}\nImitation loss dynamics", fontsize=18)
    ax.grid(True, alpha=0.3)

    if train_x:
        if len(train_x) == 1:
            ax.set_xlim(0.5, 1.5)
        else:
            ax.set_xlim(1, train_x[-1])
            _apply_sl_training_axis_format(ax, training_history, average_window)

    values_for_ylim = list(train_total_loss) + list(validation_total_loss)
    y_lower, y_upper = compute_ylim(values_for_ylim, None, None)
    ax.set_ylim(y_lower, y_upper)
    ax.legend(fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    plt.tight_layout()

    plt.savefig(output_path)
    legacy_output = os.path.join(results_dir, "imitation_loss_dynamics.png")
    if os.path.abspath(output_path) != os.path.abspath(legacy_output):
        plt.savefig(legacy_output)
    plt.close()
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Строит график целевой функции φ по эпизодам и линии жадного алгоритма",
    )
    parser.add_argument(
        "experiment_folder",
        help="Путь до папки с входными данными эксперимента (config.yaml, tasks.json, topology.gml)",
    )
    parser.add_argument(
        "--results-dir",
        dest="results_dir",
        help="Каталог с результатами обучения (если не задан, берём последнюю найденную папку)",
    )
    parser.add_argument(
        "--iteration",
        dest="iteration_path",
        help="Путь до iterationX с эпизодными JSON-файлами (по умолчанию iteration0)",
    )
    parser.add_argument(
        "--window",
        dest="average_window",
        type=int,
        default=10,
        help="Размер блока для усреднения. 1 — без усреднения",
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        help="Путь к файлу, куда сохранить график (по умолчанию внутри папки результатов)",
    )
    parser.add_argument(
        "--ymax",
        dest="ymax",
        type=float,
        default=None,
        help="Принудительное верхнее значение оси Oy",
    )
    parser.add_argument(
        "--title",
        dest="plot_title",
        help="Заголовок графика (если не задан, используется стандартный)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment_folder = os.path.abspath(args.experiment_folder)

    results_dir = args.results_dir
    if results_dir is None:
        if os.path.isdir(os.path.join(experiment_folder, "iteration0")):
            results_dir = experiment_folder
        else:
            results_dir = find_latest_run(experiment_folder)
    results_dir = os.path.abspath(results_dir)

    iteration_path = args.iteration_path
    if iteration_path is None:
        iteration_path = os.path.join(results_dir, "iteration0")
    iteration_path = os.path.abspath(iteration_path)

    if not os.path.exists(iteration_path):
        raise RuntimeError(f"Папка с эпизодами не найдена: {iteration_path}")

    average_window = max(1, args.average_window)

    output_path = args.output_path
    if output_path is None:
        output_path = os.path.join(results_dir, "phi_vs_greedy.png")
    output_path = os.path.abspath(output_path)

    plot_path = build_plot(
        experiment_folder,
        results_dir,
        iteration_path,
        output_path,
        average_window,
        args.ymax,
        args.plot_title,
    )
    cost_penalty_path = os.path.join(results_dir, "cost_penalty_vs_greedy.png")
    cost_penalty_path = os.path.abspath(cost_penalty_path)
    cost_penalty_path = build_cost_penalty_plot(
        experiment_folder,
        results_dir,
        iteration_path,
        cost_penalty_path,
        average_window,
        args.plot_title,
    )
    imitation_loss_path = None
    if _is_sl_validation_series(iteration_path):
        imitation_loss_output = os.path.join(results_dir, "imitation_loss_dynamics.png")
        imitation_loss_output = os.path.abspath(imitation_loss_output)
        imitation_loss_path = build_sl_imitation_loss_plot(
            results_dir,
            iteration_path,
            imitation_loss_output,
            average_window,
            args.plot_title,
        )
    print(f"График сохранён в {plot_path}")
    print()
    print(f"Cost/penalty график сохранён в {cost_penalty_path}")
    if imitation_loss_path is not None:
        print()
        print(f"Imitation loss график сохранён в {imitation_loss_path}")


if __name__ == "__main__":
    main()
