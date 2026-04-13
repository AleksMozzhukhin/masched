import argparse
import copy
import importlib
import json
import os
import shutil
from datetime import datetime
from glob import glob
from typing import Any

import optuna
import yaml

from cfn_stand.config import Config
from cfn_stand.controller import ExperimentController
from cfn_stand.history import HistoryTracker
from cfn_stand.logger import init_logger
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.resource_manager import ResourceManager

DEFAULT_SEARCH_SPACE = {
    "mate.greedy_epsilon": {"type": "float", "low": 0.05, "high": 0.6},
    "mate.clip_param": {"type": "float", "low": 0.05, "high": 0.3},
    "mate.entropy_loss_factor": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
    "mate.epsilon_min": {"type": "float", "low": 0.01, "high": 0.2},
    "mate.epsilon_decrease_value": {"type": "float", "low": 0.0, "high": 0.01},
}


def dynamic_import_function(object_path: str):
    module, obj_name, func_name = object_path.rsplit(".", 2)
    imported_module = importlib.import_module(module)
    obj_class = getattr(imported_module, obj_name)
    return getattr(obj_class, func_name)


def dynamic_import(object_path: str, **module_kwargs):
    module, obj_name = object_path.rsplit(".", 1)
    imported_module = importlib.import_module(module)
    obj_class = getattr(imported_module, obj_name)
    return obj_class(**module_kwargs)


def read_yaml(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        data = yaml.load(f, Loader=yaml.Loader)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def write_yaml(path: str, data: dict[str, Any]) -> None:
    with open(path, "w") as f:
        yaml.dump(data, f, sort_keys=False, allow_unicode=False)


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def set_by_path(config_dict: dict[str, Any], path: str, value: Any) -> None:
    keys = path.split(".")
    cursor = config_dict
    for key in keys[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            raise KeyError(f"Config path '{path}' has unknown section '{key}'")
        cursor = cursor[key]
    cursor[keys[-1]] = value


def suggest_value(trial: optuna.trial.Trial, name: str, spec: dict[str, Any]) -> Any:
    param_type = spec.get("type", "float")
    if param_type == "float":
        return trial.suggest_float(
            name,
            spec["low"],
            spec["high"],
            log=bool(spec.get("log", False)),
        )
    if param_type == "int":
        return trial.suggest_int(
            name,
            spec["low"],
            spec["high"],
            step=int(spec.get("step", 1)),
            log=bool(spec.get("log", False)),
        )
    if param_type == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    raise ValueError(f"Unknown search space type '{param_type}' for '{name}'")


def load_search_space(path: str | None) -> dict[str, dict[str, Any]]:
    if not path:
        return DEFAULT_SEARCH_SPACE
    data = read_yaml(path)
    if "search_space" in data:
        data = data["search_space"]
    if not isinstance(data, dict):
        raise ValueError("search_space must be a mapping of param -> spec")
    return data


def prepare_result_dir(output_dir: str, trial_number: int) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d,%H-%M-%S")
    trial_dir = os.path.join(output_dir, f"trial_{trial_number}_{timestamp}")
    os.makedirs(trial_dir, exist_ok=False)
    return trial_dir


def _copy_input_files(experiment_folder: str, trial_dir: str, config_dict: dict[str, Any]) -> None:
    copied_names: set[str] = set()

    def copy_if_exists(source_path: str) -> None:
        if not os.path.isfile(source_path):
            return
        target_name = os.path.basename(source_path)
        if target_name in copied_names:
            return
        shutil.copy(source_path, os.path.join(trial_dir, target_name))
        copied_names.add(target_name)

    for task_path in sorted(glob(os.path.join(experiment_folder, "tasks*.json"))):
        copy_if_exists(task_path)

    copy_if_exists(os.path.join(experiment_folder, "topology.gml"))
    copy_if_exists(os.path.join(experiment_folder, "logging.yaml"))
    write_yaml(os.path.join(trial_dir, "config.yaml"), config_dict)


def _copy_result_inputs(trial_dir: str, result_path: str) -> None:
    for file_name in ("config.yaml", "tasks.json", "topology.gml", "logging.yaml"):
        source_path = os.path.join(trial_dir, file_name)
        if os.path.isfile(source_path):
            shutil.copy(source_path, os.path.join(result_path, file_name))


def _extract_metric(metrics: dict[str, Any], key: str) -> float:
    value = metrics.get(key)
    if isinstance(value, list):
        if not value:
            return 0.0
        return float(value[-1])
    if value is None:
        return 0.0
    return float(value)


def _summarize_sl_eval_metrics(metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(metrics, dict):
        return None
    return {
        "phi": _extract_metric(metrics, "phi"),
        "penalty": _extract_metric(metrics, "penalties"),
        "penalty_unscaled": _extract_metric(metrics, "penalties_unscaled"),
        "tasks_placed": int(metrics.get("tasks_placed", 0) or 0),
    }


def _load_sl_best_validation_payload(result_path: str) -> dict[str, Any]:
    best_validation_path = os.path.join(result_path, "iteration0", "sl_best_validation.json")
    payload = read_json(best_validation_path)
    if not isinstance(payload, dict) or "mean_score" not in payload:
        raise ValueError(f"Unexpected SL validation payload at {best_validation_path}")
    return payload


def _sl_best_validation_summary(result_path: str) -> dict[str, Any]:
    best_validation_path = os.path.join(result_path, "iteration0", "sl_best_validation.json")
    best_validation = _load_sl_best_validation_payload(result_path)
    eval_metrics_path = os.path.join(result_path, "iteration0", "sl_eval_metrics.json")
    eval_metrics = read_json(eval_metrics_path) if os.path.isfile(eval_metrics_path) else None
    return {
        "stage": best_validation.get("stage"),
        "epoch": best_validation.get("epoch"),
        "selection_metric": best_validation.get("selection_metric"),
        "mean_score": float(best_validation["mean_score"]),
        "suites": [
            {
                "name": suite.get("name"),
                "score": float(suite.get("score", 0.0)),
                "metrics": _summarize_sl_eval_metrics(suite.get("metrics")),
            }
            for suite in list(best_validation.get("suites") or [])
        ],
        "final_eval": _summarize_sl_eval_metrics(eval_metrics),
        "source_path": best_validation_path,
    }


def run_experiment(experiment_folder: str, trial_dir: str, model_dir: str | None) -> tuple[str, float, float]:
    config = Config.config()
    assert config is not None, "Config must be loaded before running experiment"
    config_dict = config.model_dump()
    _copy_input_files(experiment_folder, trial_dir, config_dict)

    result_path = os.path.join(trial_dir, "run")
    os.makedirs(result_path, exist_ok=True)
    _copy_result_inputs(trial_dir, result_path)

    PhiCalculator.set_plot_folder(result_path)
    HistoryTracker.set_result_folder(result_path)
    init_logger(os.path.join(result_path, config.log_path), config.log_level, ["matplotlib"])

    phi_func = dynamic_import_function(config.phi)
    path_calculator = dynamic_import(config.path_calculator)

    resource_manager = ResourceManager(
        path_calculator,
        max_part_estimation_steps=config.mate.max_part_estimation_steps,
    )
    algo = dynamic_import(
        config.algorithm,
        resource_manager=resource_manager,
        phi_func=phi_func,
        experiment_dir=result_path,
        model_dir=model_dir,
    )
    controller = ExperimentController(
        trial_dir,
        config.mate.episode_duration,
        config.iterations,
        algo,
        path_calculator,
        phi_func,
        resource_manager,
        result_path,
        config.mate.phi_final_interval,
    )
    phi_value, penalty_value = controller.run()
    return result_path, float(phi_value), float(penalty_value)


def build_objective(metric: str):
    if metric == "phi":
        return lambda phi_value, penalty_value, result_path: (phi_value, None)
    if metric == "penalty":
        return lambda phi_value, penalty_value, result_path: (penalty_value, None)
    if metric == "phi_minus_penalty":
        return lambda phi_value, penalty_value, result_path: (phi_value - penalty_value, None)
    if metric == "sl_best_validation_phi":
        return lambda phi_value, penalty_value, result_path: (
            float(_load_sl_best_validation_payload(result_path)["mean_score"]),
            _sl_best_validation_summary(result_path),
        )
    raise ValueError(f"Unknown metric '{metric}'")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_folder", type=str, help="path to experiment folder")
    parser.add_argument("--model", type=str, default=None, help="optional path to model checkpoints")
    parser.add_argument("--output-dir", type=str, default=None, help="where to store trial outputs")
    parser.add_argument("--search-space", type=str, default=None, help="YAML file with Optuna search space")
    parser.add_argument("--study-name", type=str, default="optuna_study")
    parser.add_argument("--storage", type=str, default=None, help="Optuna storage URL (e.g. sqlite:///optuna.db)")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--direction", type=str, default="minimize", choices=["minimize", "maximize"])
    parser.add_argument("--metric", type=str, default="phi",
                        choices=["phi", "penalty", "phi_minus_penalty", "sl_best_validation_phi"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or os.path.join(args.experiment_folder, "optuna_runs")
    os.makedirs(output_dir, exist_ok=True)

    base_config = read_yaml(os.path.join(args.experiment_folder, "config.yaml"))
    search_space = load_search_space(args.search_space)
    objective_metric = build_objective(args.metric)

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    if args.storage:
        study = optuna.create_study(
            study_name=args.study_name,
            direction=args.direction,
            sampler=sampler,
            storage=args.storage,
            load_if_exists=True,
        )
    else:
        study = optuna.create_study(
            study_name=args.study_name,
            direction=args.direction,
            sampler=sampler,
        )

    def objective(trial: optuna.trial.Trial) -> float:
        config_dict = copy.deepcopy(base_config)
        trial_params = {}
        for path, spec in search_space.items():
            value = suggest_value(trial, path, spec)
            set_by_path(config_dict, path, value)
            trial_params[path] = value

        Config.load_config_from_dict(config_dict)
        trial_dir = prepare_result_dir(output_dir, trial.number)
        result_path, phi_value, penalty_value = run_experiment(
            args.experiment_folder,
            trial_dir,
            args.model,
        )
        objective_value, extra_summary = objective_metric(phi_value, penalty_value, result_path)
        summary_path = os.path.join(trial_dir, "trial_summary.json")
        summary_payload = {
            "trial_number": trial.number,
            "metric": args.metric,
            "objective_value": objective_value,
            "phi": phi_value,
            "penalty": penalty_value,
            "params": trial_params,
            "run_dir": result_path,
        }
        if extra_summary is not None:
            summary_payload["metric_details"] = extra_summary
        with open(summary_path, "w") as f:
            json.dump(summary_payload, f, indent=2)
        return objective_value

    study.optimize(objective, n_trials=args.n_trials)
    best_params = dict(study.best_params)
    best_config = copy.deepcopy(base_config)
    for path, value in best_params.items():
        set_by_path(best_config, path, value)

    best_config_path = os.path.join(output_dir, "best_config.yaml")
    write_yaml(best_config_path, best_config)
    best_summary_path = os.path.join(output_dir, "best_summary.json")
    with open(best_summary_path, "w") as f:
        json.dump(
            {
                "best_value": study.best_value,
                "best_params": best_params,
                "direction": args.direction,
                "metric": args.metric,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
