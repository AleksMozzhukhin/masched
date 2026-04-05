from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import sys
from dataclasses import dataclass
from glob import glob
from typing import Any

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import Patch

from cfn_stand.algorithm.greedy_run import GreedyAlgorithm
from cfn_stand.algorithm.sl.runner import SupervisedRunner
from cfn_stand.config import Config
from cfn_stand.data_structures.tasks import Tasks
from cfn_stand.data_structures.topology import Topology
from cfn_stand.history import HistoryTracker
from cfn_stand.import_utils import dynamic_import, dynamic_import_function
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.resource_manager import ResourceManager

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class TaskSuite:
    name: str
    path: str
    kind: str


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)-8s| %(message)s",
    )


def _load_config(config_dir: str):
    Config.load_config(config_dir)
    cfg = Config.config()
    if cfg is None:
        raise RuntimeError(f"Failed to load config from {config_dir}")
    if cfg.sl is None:
        raise RuntimeError("Config.sl is not defined. This script expects an SL config.")
    return cfg


def _resolve_results_dir(experiment_folder: str, results_dir: str | None) -> str:
    if results_dir:
        candidates = []
        if os.path.isabs(results_dir):
            candidates.append(results_dir)
        else:
            candidates.append(results_dir)
            candidates.append(os.path.join(experiment_folder, results_dir))

        for candidate in candidates:
            if not os.path.isdir(candidate):
                continue
            if not os.path.isdir(os.path.join(candidate, "iteration0")):
                continue
            return os.path.abspath(candidate)

        raise FileNotFoundError(f"Results dir not found or missing iteration0: {results_dir}")

    candidates: list[str] = []
    for entry in os.listdir(experiment_folder):
        full_path = os.path.join(experiment_folder, entry)
        if not os.path.isdir(full_path):
            continue
        if os.path.isdir(os.path.join(full_path, "iteration0")):
            candidates.append(full_path)

    if not candidates:
        raise RuntimeError(f"No result runs with iteration0 found in {experiment_folder}")

    candidates.sort(key=os.path.getmtime, reverse=True)
    return os.path.abspath(candidates[0])


def _resolve_model_dir(results_dir: str, explicit_model_dir: str | None, prefer_best: bool) -> str:
    if explicit_model_dir:
        model_dir = explicit_model_dir
        if not os.path.isabs(model_dir):
            model_dir = os.path.join(results_dir, model_dir)
        model_dir = os.path.abspath(model_dir)
        if not os.path.exists(os.path.join(model_dir, "policy.pt")):
            raise FileNotFoundError(f"policy.pt not found in model dir: {model_dir}")
        return model_dir

    default_model_dir = os.path.join(results_dir, "iteration0", "model")
    best_model_dir = os.path.join(default_model_dir, "best")
    if prefer_best and os.path.exists(os.path.join(best_model_dir, "policy.pt")):
        return best_model_dir
    if os.path.exists(os.path.join(default_model_dir, "policy.pt")):
        return default_model_dir
    raise FileNotFoundError(f"No policy.pt found in {default_model_dir} or {best_model_dir}")


def _discover_task_suites(
    experiment_folder: str,
    explicit_task_files: list[str] | None,
    validation_task_files: list[str] | None = None,
    suite_mode: str = "validation",
    include_train: bool = False,
) -> list[TaskSuite]:
    if explicit_task_files:
        task_paths: list[str] = []
        for task_file in explicit_task_files:
            candidate = task_file
            if not os.path.isabs(candidate):
                candidate = os.path.join(experiment_folder, task_file)
            candidate = os.path.abspath(candidate)
            if not os.path.exists(candidate):
                raise FileNotFoundError(f"Task file not found: {task_file}")
            task_paths.append(candidate)
    else:
        if suite_mode == "validation" and validation_task_files:
            task_paths = []
            if include_train:
                train_path = os.path.join(experiment_folder, "tasks.json")
                if os.path.exists(train_path):
                    task_paths.append(os.path.abspath(train_path))
            for task_file in validation_task_files:
                candidate = task_file
                if not os.path.isabs(candidate):
                    candidate = os.path.join(experiment_folder, task_file)
                candidate = os.path.abspath(candidate)
                if not os.path.exists(candidate):
                    raise FileNotFoundError(f"Validation task file not found: {task_file}")
                task_paths.append(candidate)
        else:
            task_paths = sorted(glob(os.path.join(experiment_folder, "tasks*.json")))
            if not task_paths:
                raise RuntimeError(f"No tasks*.json files found in {experiment_folder}")

    def suite_sort_key(path: str):
        base = os.path.basename(path)
        return (0 if base == "tasks.json" else 1, base.lower())

    unique_task_paths: list[str] = []
    seen_hashes: set[str] = set()
    for path in sorted(task_paths, key=suite_sort_key):
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            digest.update(f.read())
        file_hash = digest.hexdigest()
        if file_hash in seen_hashes:
            LOG.info("Skipping duplicate task suite by content: %s", os.path.basename(path))
            continue
        seen_hashes.add(file_hash)
        unique_task_paths.append(path)

    suites: list[TaskSuite] = []
    for path in unique_task_paths:
        base = os.path.basename(path)
        suites.append(
            TaskSuite(
                name=base,
                path=os.path.abspath(path),
                kind="train" if base == "tasks.json" else "validation",
            )
        )
    return suites


def _init_runtime(config_dir: str, task_start_times: list[int], n_nodes: int, result_folder: str) -> tuple[Any, Any]:
    cfg = _load_config(config_dir)
    path_calculator = dynamic_import(cfg.path_calculator)
    phi_func = dynamic_import_function(cfg.phi)
    os.makedirs(result_folder, exist_ok=True)
    HistoryTracker.set_result_folder(result_folder)
    PhiCalculator.set_plot_folder(result_folder)
    PhiCalculator.init_from_config()
    PhiCalculator.init_input_data_values(task_start_times, n_nodes)
    return cfg, path_calculator, phi_func


def _build_runner(
    config_dir: str,
    experiment_folder: str,
    model_dir: str,
    checkpoint_dir: str,
) -> SupervisedRunner:
    cfg, path_calculator, phi_func = _init_runtime(
        config_dir=config_dir,
        task_start_times=[],
        n_nodes=len(Topology(os.path.join(experiment_folder, "topology.gml")).get().nodes()),
        result_folder=checkpoint_dir,
    )

    topology = Topology(os.path.join(experiment_folder, "topology.gml")).get()
    resource_manager = ResourceManager(
        path_calculator,
        max_part_estimation_steps=cfg.mate.max_part_estimation_steps,
    )
    resource_manager.initialize_topology(copy.deepcopy(topology))

    runner = SupervisedRunner(
        topology_object=topology,
        resource_manager=resource_manager,
        phi_func=phi_func,
        checkpoint_dir=checkpoint_dir,
        save_checkpoints=False,
        reload_model=True,
        model_dir=model_dir,
        input_dir=experiment_folder,
    )
    return runner


def _extract_metric_value(metrics: dict[str, Any], key: str) -> float:
    value = metrics.get(key)
    if isinstance(value, list):
        if not value:
            return 0.0
        return float(value[-1])
    if value is None:
        return 0.0
    return float(value)


def _evaluate_imitation_loss(runner: SupervisedRunner, tasks: list[Any], suite_dir: str) -> dict[str, Any]:
    runner.update(tasks, suite_dir)
    PhiCalculator.end_iteration()
    return runner.evaluate_imitation_on_tasks(tasks)


def _evaluate_sl_rollout(runner: SupervisedRunner, tasks: list[Any], suite_dir: str) -> dict[str, Any]:
    runner.update(tasks, suite_dir)
    PhiCalculator.end_iteration()
    env = runner._make_fresh_env(tasks, logging_enabled=False)
    metrics = runner.evaluate_on_env(env)
    return {
        "phi": _extract_metric_value(metrics, "phi"),
        "penalty_unscaled": _extract_metric_value(metrics, "penalties_unscaled"),
        "penalty_scaled": _extract_metric_value(metrics, "penalties"),
        "tasks_placed": int(metrics.get("tasks_placed", 0)),
        "raw_metrics": metrics,
    }


def _compute_last_time(resource_manager: ResourceManager, phi_final_interval: str) -> int:
    if phi_final_interval == "last_finish":
        return resource_manager.get_last_event_time()
    if phi_final_interval == "last_finish_or_spawn":
        return max(resource_manager.get_last_event_time(), resource_manager.latest_task_spawn)
    return resource_manager.latest_task_deadline


def _run_greedy_for_suite(
    config_dir: str,
    experiment_folder: str,
    suite: TaskSuite,
    cache_dir: str,
) -> dict[str, Any]:
    tasks = Tasks(suite.path).get_all()
    topology = Topology(os.path.join(experiment_folder, "topology.gml")).get()

    cfg, path_calculator, phi_func = _init_runtime(
        config_dir=config_dir,
        task_start_times=[task.start_time for task in tasks],
        n_nodes=len(topology.nodes()),
        result_folder=cache_dir,
    )

    resource_manager = ResourceManager(
        path_calculator,
        max_part_estimation_steps=cfg.mate.max_part_estimation_steps,
    )
    resource_manager.initialize_topology(copy.deepcopy(topology))

    greedy = GreedyAlgorithm(
        resource_manager=resource_manager,
        phi_func=phi_func,
        experiment_dir=cache_dir,
        model_dir=None,
    )
    greedy.step(copy.deepcopy(topology), copy.deepcopy(tasks), iteration_num=0)

    last_time = _compute_last_time(resource_manager, str(cfg.mate.phi_final_interval))
    resource_manager.perform_events(last_time + 1)

    penalty_unscaled = float(resource_manager.penalty_history.penalty_sum(0, last_time))
    penalty_scaled = float(penalty_unscaled * float(cfg.mate.penalty_scaling))
    phi_value = float(phi_func(resource_manager.resource_history, resource_manager.penalty_history, 0, last_time))
    tasks_placed = int(len(getattr(greedy, "placements", [])))

    payload = {
        "suite_name": suite.name,
        "suite_path": suite.path,
        "task_count": len(tasks),
        "phi": phi_value,
        "penalty_unscaled": penalty_unscaled,
        "penalty_scaled": penalty_scaled,
        "tasks_placed": tasks_placed,
        "greedy_phi_final": float(greedy.final_phi) if greedy.final_phi is not None else phi_value,
        "greedy_penalty_final": float(greedy.episode_penalty),
        "computed": True,
    }

    with open(os.path.join(cache_dir, "baseline_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload


def _load_or_compute_greedy(
    config_dir: str,
    experiment_folder: str,
    suite: TaskSuite,
    cache_root: str,
) -> tuple[dict[str, Any], str]:
    suite_slug = os.path.splitext(suite.name)[0]
    cache_dir = os.path.join(cache_root, suite_slug)
    os.makedirs(cache_dir, exist_ok=True)
    metrics_path = os.path.join(cache_dir, "baseline_metrics.json")

    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        required = {"phi", "penalty_unscaled", "tasks_placed"}
        if required.issubset(data.keys()):
            return data, "cached"

    data = _run_greedy_for_suite(
        config_dir=config_dir,
        experiment_folder=experiment_folder,
        suite=suite,
        cache_dir=cache_dir,
    )
    return data, "computed"


def _plot_grouped_bar(
    output_path: str,
    title: str,
    ylabel: str,
    suite_names: list[str],
    series: list[tuple[str, list[float]]],
    suite_kinds: list[str] | None = None,
    series_annotations: list[list[str | None]] | None = None,
) -> None:
    if not suite_names:
        return

    x = np.arange(len(suite_names), dtype=np.float64)
    width = 0.8 / max(len(series), 1)
    train_indices = {
        idx
        for idx, kind in enumerate(suite_kinds or [])
        if kind == "train"
    }
    train_highlight_color = "#f6d98b"

    plt.figure(figsize=(max(10, len(suite_names) * 1.6), 5.5))
    ax = plt.gca()
    max_bar_value = max((max(values) for _, values in series if values), default=0.0)
    annotation_offset = max(max_bar_value * 0.015, 1.0)

    def _annotation_style(text: str) -> tuple[int, str]:
        if len(text) <= 7:
            return 0, "center"
        if len(text) <= 11:
            return 18, "left"
        return 28, "left"

    for train_idx in train_indices:
        ax.axvspan(
            train_idx - 0.5,
            train_idx + 0.5,
            color=train_highlight_color,
            alpha=0.28,
            zorder=0,
        )

    for idx, (label, values) in enumerate(series):
        offset = (idx - (len(series) - 1) / 2.0) * width
        bars = plt.bar(x + offset, values, width=width, label=label)
        for bar_idx, bar in enumerate(bars):
            if bar_idx not in train_indices:
                continue
            bar.set_edgecolor("black")
            bar.set_linewidth(1.3)
            bar.set_hatch("//")
        annotations = None
        if series_annotations is not None and idx < len(series_annotations):
            annotations = series_annotations[idx]
        if annotations is not None:
            for bar_idx, bar in enumerate(bars):
                if bar_idx >= len(annotations):
                    continue
                annotation = annotations[bar_idx]
                if not annotation:
                    continue
                rotation, horizontal_align = _annotation_style(annotation)
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + annotation_offset,
                    annotation,
                    ha=horizontal_align,
                    va="bottom",
                    fontsize=8,
                    rotation=rotation,
                    rotation_mode="anchor",
                )

    plt.xticks(x, suite_names, rotation=25, ha="right")
    plt.title(title)
    plt.ylabel(ylabel)
    plt.grid(True, axis="y", alpha=0.3)
    if series_annotations is not None:
        current_bottom, current_top = ax.get_ylim()
        ax.set_ylim(current_bottom, current_top + max(annotation_offset * 8.0, max_bar_value * 0.08))
    handles, labels = ax.get_legend_handles_labels()
    if train_indices:
        handles.append(
            Patch(
                facecolor=train_highlight_color,
                edgecolor="black",
                hatch="//",
                alpha=0.28,
                label="Train suite",
            )
        )
        labels.append("Train suite")
    plt.legend(handles, labels)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _build_plots(output_dir: str, results: list[dict[str, Any]]) -> None:
    train_results = [result for result in results if result["kind"] == "train"]
    validation_results = [result for result in results if result["kind"] == "validation"]

    def suite_names(rows: list[dict[str, Any]]) -> list[str]:
        return [
            f"{row['suite_name']} (train)" if row["kind"] == "train" else row["suite_name"]
            for row in rows
        ]

    def suite_kinds(rows: list[dict[str, Any]]) -> list[str]:
        return [str(row["kind"]) for row in rows]

    def values(rows: list[dict[str, Any]], *path: str) -> list[float]:
        out: list[float] = []
        for row in rows:
            cur: Any = row
            for key in path:
                cur = cur[key]
            out.append(float(cur))
        return out

    _plot_grouped_bar(
        os.path.join(output_dir, "all_imitation_loss_vs_greedy.png"),
        "Imitation loss to greedy teacher by task suite",
        "Loss",
        suite_names(results),
        [
            ("domain_loss", values(results, "imitation_loss", "domain_loss")),
            ("hg_loss", values(results, "imitation_loss", "hg_loss")),
            ("total_loss", values(results, "imitation_loss", "total_loss")),
        ],
        suite_kinds=suite_kinds(results),
    )

    if train_results:
        _plot_grouped_bar(
            os.path.join(output_dir, "train_imitation_loss_vs_greedy.png"),
            "Train imitation loss to greedy teacher",
            "Loss",
            suite_names(train_results),
            [
                ("domain_loss", values(train_results, "imitation_loss", "domain_loss")),
                ("hg_loss", values(train_results, "imitation_loss", "hg_loss")),
                ("total_loss", values(train_results, "imitation_loss", "total_loss")),
            ],
            suite_kinds=suite_kinds(train_results),
        )

    if validation_results:
        _plot_grouped_bar(
            os.path.join(output_dir, "validation_imitation_loss_vs_greedy.png"),
            "Validation imitation loss to greedy teacher",
            "Loss",
            suite_names(validation_results),
            [
                ("domain_loss", values(validation_results, "imitation_loss", "domain_loss")),
                ("hg_loss", values(validation_results, "imitation_loss", "hg_loss")),
                ("total_loss", values(validation_results, "imitation_loss", "total_loss")),
            ],
            suite_kinds=suite_kinds(validation_results),
        )

    _plot_grouped_bar(
        os.path.join(output_dir, "sl_vs_greedy_phi.png"),
        "SL vs Greedy: final phi by task suite",
        "phi",
        suite_names(results),
        [
            ("SL", values(results, "sl_rollout", "phi")),
            ("Greedy", values(results, "greedy_rollout", "phi")),
        ],
        suite_kinds=suite_kinds(results),
    )

    _plot_grouped_bar(
        os.path.join(output_dir, "sl_vs_greedy_penalty_unscaled.png"),
        "SL vs Greedy: final unscaled penalty by task suite",
        "Penalty",
        suite_names(results),
        [
            ("SL", values(results, "sl_rollout", "penalty_unscaled")),
            ("Greedy", values(results, "greedy_rollout", "penalty_unscaled")),
        ],
        suite_kinds=suite_kinds(results),
    )

    _plot_grouped_bar(
        os.path.join(output_dir, "sl_vs_greedy_tasks_placed.png"),
        "SL vs Greedy: placed tasks by task suite",
        "Tasks placed",
        suite_names(results),
        [
            ("SL", values(results, "sl_rollout", "tasks_placed")),
            ("Greedy", values(results, "greedy_rollout", "tasks_placed")),
        ],
        suite_kinds=suite_kinds(results),
        series_annotations=[
            [
                f"{int(row['sl_rollout']['tasks_placed'])}/{int(row['task_count'])}"
                for row in results
            ],
            [
                f"{int(row['greedy_rollout']['tasks_placed'])}/{int(row['task_count'])}"
                for row in results
            ],
        ],
    )


def _load_json_if_exists(path: str) -> Any:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _plot_training_loss_dynamics(results_dir: str, output_dir: str) -> None:
    history_path = os.path.join(results_dir, "iteration0", "sl_training_history.json")
    history = _load_json_if_exists(history_path)
    if not history:
        return

    x = list(range(1, len(history) + 1))
    labels = [f"{entry.get('stage', '?')}:{entry.get('epoch', '?')}" for entry in history]
    domain_loss = [float(entry.get("domain_loss", 0.0)) for entry in history]
    hg_loss = [float(entry.get("hg_loss", 0.0)) for entry in history]
    total_loss = [float(entry.get("total_loss", 0.0)) for entry in history]

    plt.figure(figsize=(max(10, len(history) * 1.1), 5.5))
    plt.plot(x, domain_loss, label="domain_loss", linewidth=2)
    plt.plot(x, hg_loss, label="hg_loss", linewidth=2)
    plt.plot(x, total_loss, label="total_loss", linewidth=2)
    plt.axhline(y=0.0, color="black", linestyle="--", linewidth=1, alpha=0.5)
    plt.xticks(x, labels, rotation=25, ha="right")
    plt.title("SL training loss dynamics")
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_loss_dynamics.png"))
    plt.close()


def _plot_validation_metric_dynamics(
    output_dir: str,
    validation_history: list[dict[str, Any]],
    results: list[dict[str, Any]],
    metric_path: tuple[str, ...],
    title: str,
    ylabel: str,
    output_name: str,
    baseline_from_results: bool = True,
    zero_baseline: bool = False,
) -> None:
    if not validation_history:
        return

    suite_names = []
    for record in validation_history:
        for suite in record.get("suites", []):
            name = suite.get("name")
            if name and name not in suite_names:
                suite_names.append(name)
    if not suite_names:
        return

    x = list(range(1, len(validation_history) + 1))
    labels = [f"{record.get('stage', '?')}:{record.get('epoch', '?')}" for record in validation_history]
    suite_to_baseline = {
        row["suite_name"]: row["greedy_rollout"]
        for row in results
    }

    plt.figure(figsize=(max(10, len(validation_history) * 1.2), 5.5))
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])

    for idx, suite_name in enumerate(suite_names):
        values = []
        for record in validation_history:
            suites = {
                suite.get("name"): suite
                for suite in record.get("suites", [])
            }
            suite_record = suites.get(suite_name)
            current: Any = suite_record
            for key in metric_path:
                if current is None:
                    break
                current = current.get(key)
            values.append(float(current) if current is not None else np.nan)

        color = color_cycle[idx % len(color_cycle)] if color_cycle else None
        plt.plot(x, values, label=f"{suite_name}", linewidth=2, color=color)

        if baseline_from_results and suite_name in suite_to_baseline:
            baseline_key = metric_path[-1]
            baseline_value = suite_to_baseline[suite_name].get(baseline_key)
            if baseline_value is not None:
                plt.axhline(
                    y=float(baseline_value),
                    linestyle="--",
                    linewidth=1.5,
                    color=color,
                    alpha=0.8,
                )

    if zero_baseline:
        plt.axhline(y=0.0, color="black", linestyle="--", linewidth=1, alpha=0.5)

    plt.xticks(x, labels, rotation=25, ha="right")
    plt.title(title)
    plt.xlabel("Validation step")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, output_name))
    plt.close()


def _build_dynamics_plots(results_dir: str, output_dir: str, results: list[dict[str, Any]]) -> None:
    _plot_training_loss_dynamics(results_dir, output_dir)

    validation_history = _load_json_if_exists(os.path.join(results_dir, "iteration0", "sl_validation_history.json"))
    if not validation_history:
        return

    _plot_validation_metric_dynamics(
        output_dir=output_dir,
        validation_history=validation_history,
        results=results,
        metric_path=("metrics", "phi"),
        title="Validation phi dynamics vs greedy",
        ylabel="phi",
        output_name="validation_phi_dynamics_vs_greedy.png",
    )

    _plot_validation_metric_dynamics(
        output_dir=output_dir,
        validation_history=validation_history,
        results=results,
        metric_path=("metrics", "penalties_unscaled"),
        title="Validation penalty dynamics vs greedy",
        ylabel="Penalty (unscaled)",
        output_name="validation_penalty_dynamics_vs_greedy.png",
    )

    _plot_validation_metric_dynamics(
        output_dir=output_dir,
        validation_history=validation_history,
        results=results,
        metric_path=("metrics", "tasks_placed"),
        title="Validation tasks placed dynamics vs greedy",
        ylabel="Tasks placed",
        output_name="validation_tasks_placed_dynamics_vs_greedy.png",
    )

    has_imitation = any(
        suite.get("imitation") is not None
        for record in validation_history
        for suite in record.get("suites", [])
    )
    if has_imitation:
        _plot_validation_metric_dynamics(
            output_dir=output_dir,
            validation_history=validation_history,
            results=results,
            metric_path=("imitation", "total_loss"),
            title="Validation imitation loss dynamics to greedy",
            ylabel="Loss",
            output_name="validation_imitation_loss_dynamics.png",
            baseline_from_results=False,
            zero_baseline=True,
        )


def _save_summary(
    output_dir: str,
    experiment_folder: str,
    results_dir: str,
    model_dir: str,
    results: list[dict[str, Any]],
) -> str:
    payload = {
        "experiment_folder": experiment_folder,
        "results_dir": results_dir,
        "model_dir": model_dir,
        "suites": results,
    }
    summary_path = os.path.join(output_dir, "sl_vs_greedy_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare saved SL policy against greedy teacher on train/validation task suites.",
    )
    parser.add_argument(
        "experiment_folder",
        help="Folder with config.yaml, topology.gml and tasks*.json",
    )
    parser.add_argument(
        "--results-dir",
        dest="results_dir",
        help="Run directory with iteration0/model. If omitted, latest run is used.",
    )
    parser.add_argument(
        "--model-dir",
        dest="model_dir",
        help="Explicit model directory containing policy.pt. By default uses iteration0/model/best if present.",
    )
    parser.add_argument(
        "--task-files",
        nargs="*",
        default=None,
        help="Optional explicit task files to compare. By default uses all tasks*.json in experiment folder.",
    )
    parser.add_argument(
        "--suite-mode",
        choices=["validation", "all"],
        default="validation",
        help="Which suites to compare when --task-files is not provided. "
             "'validation' uses config.sl.validation_task_files, 'all' uses all tasks*.json.",
    )
    parser.add_argument(
        "--include-train",
        dest="include_train",
        action="store_true",
        help="Also include tasks.json when --suite-mode validation is used.",
    )
    parser.add_argument(
        "--exclude-train",
        dest="include_train",
        action="store_false",
        help="Do not include tasks.json when --suite-mode validation is used.",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        default=None,
        help="Where to write comparison JSON and plots. Default: <results_dir>/sl_greedy_comparison",
    )
    parser.add_argument(
        "--no-best",
        action="store_true",
        help="Do not prefer iteration0/model/best even if it exists.",
    )
    parser.set_defaults(include_train=True)
    return parser.parse_args()


def main() -> None:
    _configure_logging()
    args = parse_args()

    experiment_folder = os.path.abspath(args.experiment_folder)
    results_dir = _resolve_results_dir(experiment_folder, args.results_dir)
    model_dir = _resolve_model_dir(results_dir, args.model_dir, prefer_best=not args.no_best)
    config_dir = results_dir if os.path.exists(os.path.join(results_dir, "config.yaml")) else experiment_folder
    cfg = _load_config(config_dir)
    output_dir = os.path.abspath(args.output_dir) if args.output_dir else os.path.join(results_dir, "sl_greedy_comparison")
    os.makedirs(output_dir, exist_ok=True)

    suites = _discover_task_suites(
        experiment_folder,
        args.task_files,
        validation_task_files=list(getattr(cfg.sl, "validation_task_files", []) or []),
        suite_mode=str(args.suite_mode),
        include_train=bool(args.include_train),
    )
    runner = _build_runner(
        config_dir=config_dir,
        experiment_folder=experiment_folder,
        model_dir=model_dir,
        checkpoint_dir=output_dir,
    )
    greedy_cache_root = os.path.join(output_dir, "greedy_cache")
    os.makedirs(greedy_cache_root, exist_ok=True)

    topology = Topology(os.path.join(experiment_folder, "topology.gml")).get()
    n_nodes = len(topology.nodes())
    results: list[dict[str, Any]] = []

    for suite in suites:
        LOG.info("Comparing suite: %s", suite.name)
        tasks = Tasks(suite.path).get_all()
        suite_dir = os.path.join(output_dir, os.path.splitext(suite.name)[0])
        os.makedirs(suite_dir, exist_ok=True)

        PhiCalculator.init_from_config()
        PhiCalculator.init_input_data_values([task.start_time for task in tasks], n_nodes)
        imitation_loss = _evaluate_imitation_loss(runner, tasks, suite_dir)

        PhiCalculator.init_from_config()
        PhiCalculator.init_input_data_values([task.start_time for task in tasks], n_nodes)
        sl_rollout = _evaluate_sl_rollout(runner, tasks, suite_dir)

        PhiCalculator.init_from_config()
        PhiCalculator.init_input_data_values([task.start_time for task in tasks], n_nodes)
        greedy_rollout, greedy_source = _load_or_compute_greedy(
            config_dir=config_dir,
            experiment_folder=experiment_folder,
            suite=suite,
            cache_root=greedy_cache_root,
        )

        results.append(
            {
                "suite_name": suite.name,
                "suite_path": suite.path,
                "kind": suite.kind,
                "task_count": len(tasks),
                "imitation_loss": imitation_loss,
                "sl_rollout": {
                    "phi": float(sl_rollout["phi"]),
                    "penalty_unscaled": float(sl_rollout["penalty_unscaled"]),
                    "penalty_scaled": float(sl_rollout["penalty_scaled"]),
                    "tasks_placed": int(sl_rollout["tasks_placed"]),
                },
                "greedy_rollout": {
                    "phi": float(greedy_rollout["phi"]),
                    "penalty_unscaled": float(greedy_rollout["penalty_unscaled"]),
                    "penalty_scaled": float(greedy_rollout["penalty_scaled"]),
                    "tasks_placed": int(greedy_rollout["tasks_placed"]),
                    "source": greedy_source,
                },
                "delta_sl_minus_greedy": {
                    "phi": float(sl_rollout["phi"] - greedy_rollout["phi"]),
                    "penalty_unscaled": float(sl_rollout["penalty_unscaled"] - greedy_rollout["penalty_unscaled"]),
                    "tasks_placed": int(sl_rollout["tasks_placed"] - greedy_rollout["tasks_placed"]),
                },
            }
        )

    summary_path = _save_summary(
        output_dir=output_dir,
        experiment_folder=experiment_folder,
        results_dir=results_dir,
        model_dir=model_dir,
        results=results,
    )
    _build_plots(output_dir, results)

    LOG.info("Saved comparison summary: %s", summary_path)
    LOG.info("Saved plots in: %s", output_dir)


if __name__ == "__main__":
    main()
