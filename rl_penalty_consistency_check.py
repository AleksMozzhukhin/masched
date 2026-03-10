import argparse
import json
import os
import re
import shutil
import time
from datetime import datetime

from cfn_stand.config import Config
from cfn_stand.history import HistoryTracker
from cfn_stand.logger import init_logger
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.resource_manager import ResourceManager
from cfn_stand.data_structures.inputs import InputData
from cfn_stand.import_utils import dynamic_import, dynamic_import_function
from cfn_stand.penalty_consistency import replay_schedule_penalty


def _unwrap_series(data):
    while isinstance(data, list) and len(data) == 1 and isinstance(data[0], list):
        data = data[0]
    return data


def _find_latest_iteration_dir(run_dir):
    candidates = []
    for name in os.listdir(run_dir):
        if not name.startswith("iteration"):
            continue
        suffix = name[len("iteration"):]
        if not suffix.isdigit():
            continue
        candidates.append((int(suffix), name))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return os.path.join(run_dir, candidates[-1][1])


def _find_latest_metric_file(iteration_dir, prefix):
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)-(\d+)\.json$")
    matches = []
    for name in os.listdir(iteration_dir):
        m = pattern.match(name)
        if not m:
            continue
        start = int(m.group(1))
        end = int(m.group(2))
        matches.append((end, start, name))
    if not matches:
        return None
    matches.sort()
    return os.path.join(iteration_dir, matches[-1][2])


def _run_from_existing(run_dir, args):
    run_dir = os.path.abspath(run_dir)
    for name in ("config.yaml", "tasks.json", "topology.gml"):
        if not os.path.exists(os.path.join(run_dir, name)):
            raise RuntimeError(f"Missing {name} in run folder: {run_dir}")

    Config.load_config(run_dir)
    cfg = Config.config()
    cfg.mate.strict_test_period = int(getattr(args, "strict_test", 0) or 0)
    cfg.mate.detailed_mode = bool(getattr(args, "detailed", False))
    if getattr(args, "episodes", 0) > 0:
        cfg.mate.episodes = int(args.episodes)
    if getattr(args, "device", None) is not None:
        cfg.mate.device_preference = args.device
    if getattr(args, "num_envs", None) is not None:
        if str(args.num_envs).lower() in ("none", "null", "default"):
            cfg.mate.num_envs = None
        else:
            cfg.mate.num_envs = int(args.num_envs)
    else:
        cfg.mate.num_envs = 1

    init_logger(os.path.join(run_dir, "penalty_check.log"), cfg.log_level, ["matplotlib"])
    PhiCalculator.set_plot_folder(run_dir)
    HistoryTracker.set_result_folder(run_dir)

    phi_func = dynamic_import_function(cfg.phi)
    path_calculator = dynamic_import(cfg.path_calculator)

    input_data = InputData(run_dir)
    topology = input_data.topology.get()
    tasks = input_data.tasks.get_all()

    PhiCalculator.init_from_config()
    PhiCalculator.init_input_data_values([t.start_time for t in tasks], len(topology.nodes()))

    iteration_dir = _find_latest_iteration_dir(run_dir)
    if iteration_dir is None:
        raise RuntimeError(f"No iteration* folder found in {run_dir}")

    model_dir = args.model or os.path.join(iteration_dir, "model")
    if not os.path.isdir(model_dir):
        raise RuntimeError(f"Model directory not found: {model_dir}")

    resource_manager = ResourceManager(
        path_calculator, max_part_estimation_steps=cfg.mate.max_part_estimation_steps
    )
    resource_manager.initialize_topology(topology)

    from cfn_stand.algorithm.mate.lib.run_experiment import Runner
    runner = Runner(
        topology_object=topology,
        resource_manager=resource_manager,
        phi_func=phi_func,
        reload_model=True,
        model_dir=model_dir,
        checkpoint_dir=model_dir,
        save_checkpoints=False,
    )
    runner.update(tasks, model_dir)

    metrics = runner.agent.evaluate_on_env(runner.env, eps=0.0, device=str(runner.agent.device))
    penalties_unscaled = metrics.get("penalties_unscaled", [])
    penalty_a = float(penalties_unscaled[-1]) if penalties_unscaled else 0.0
    penalty_a_sum = float(sum(penalties_unscaled[:-1])) if len(penalties_unscaled) > 1 else penalty_a

    chosen_nodes = metrics.get("chosen_nodes", [])
    penalty_b = replay_schedule_penalty(tasks, chosen_nodes, topology, path_calculator, cfg)

    diff = penalty_a - penalty_b
    rel = diff / penalty_b if penalty_b != 0 else float("inf")

    payload = {
        "run_dir": run_dir,
        "iteration_dir": iteration_dir,
        "model_dir": model_dir,
        "penalty_from_rl_history": penalty_a,
        "penalty_from_rl_history_sum_steps": penalty_a_sum,
        "penalty_from_replay_schedule": penalty_b,
        "diff": diff,
        "relative_diff": rel,
    }

    out_path = os.path.join(run_dir, "penalty_consistency_check.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("Penalty consistency check (from existing run):")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Results saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_folder", type=str,
                        help="path to folder that contains experiment input data")
    parser.add_argument("-n", "--name", type=str, default="",
                        help="description of the experiment")
    parser.add_argument("-m", "--model", type=str, default=None,
                        help="path to folder of saved model to load into current experiment")
    parser.add_argument("--strict-test", type=int, default=0,
                        help="Run sequential evaluation on full dataset every N episodes. 0 to disable.")
    parser.add_argument("--episodes", type=int, default=0,
                        help="Number of episodes to run")
    parser.add_argument("--detailed", action="store_true",
                        help="Detailed mode: force strict_test_period=1 and plot train+validation each episode.")
    parser.add_argument("--device", type=str, default=None,
                        choices=["auto", "cpu", "cuda", "mps"],
                        help="Training device preference: auto/cpu/cuda/mps")
    parser.add_argument("--num-envs", type=str, default=None,
                        help="Number of parallel envs. Use \"none\" to keep config/default.")
    parser.add_argument("--run-dir", type=str, default=None,
                        help="Use an existing experiment run folder (skip training).")
    args = parser.parse_args()

    if args.run_dir:
        _run_from_existing(args.run_dir, args)
        return

    Config.load_config(args.experiment_folder)
    config = Config.config()
    config.mate.strict_test_period = args.strict_test
    config.mate.detailed_mode = bool(args.detailed)
    if args.episodes > 0:
        config.mate.episodes = args.episodes
    if args.device is not None:
        config.mate.device_preference = args.device
    if args.num_envs is not None:
        if str(args.num_envs).lower() in ("none", "null", "default"):
            config.mate.num_envs = None
        else:
            config.mate.num_envs = int(args.num_envs)

    folder_name = datetime.now().strftime("%Y-%m-%d,%H-%M-%S")
    result_path = os.path.join(args.experiment_folder, args.name + "_" + folder_name)
    os.mkdir(result_path)
    shutil.copy(os.path.join(args.experiment_folder, "config.yaml"), result_path)
    shutil.copy(os.path.join(args.experiment_folder, "tasks.json"), result_path)
    shutil.copy(os.path.join(args.experiment_folder, "topology.gml"), result_path)
    PhiCalculator.set_plot_folder(result_path)
    HistoryTracker.set_result_folder(result_path)

    init_logger(os.path.join(result_path, config.log_path), config.log_level, ["matplotlib"])

    phi_func = dynamic_import_function(config.phi)
    path_calculator = dynamic_import(config.path_calculator)
    resource_manager = ResourceManager(
        path_calculator, max_part_estimation_steps=config.mate.max_part_estimation_steps
    )
    algo = dynamic_import(
        config.algorithm,
        resource_manager=resource_manager,
        phi_func=phi_func,
        experiment_dir=result_path,
        model_dir=args.model,
    )

    input_data = InputData(args.experiment_folder)
    topology = input_data.topology.get()
    tasks = input_data.tasks.get_all()

    # Run the standard experiment pipeline
    from cfn_stand.controller import ExperimentController
    controller = ExperimentController(
        args.experiment_folder, config.mate.episode_duration, config.iterations,
        algo, path_calculator, phi_func, resource_manager, result_path,
        config.mate.phi_final_interval
    )
    controller.run()

    runner = getattr(algo, "_runner", None)
    if runner is None or getattr(runner, "agent", None) is None or getattr(runner, "env", None) is None:
        raise RuntimeError("Algorithm does not expose Runner/agent/env; cannot run RL penalty check.")

    runner.env.set_current_tasks(tasks)
    metrics = runner.agent.evaluate_on_env(runner.env, eps=0.0, device=str(runner.agent.device))

    penalties_unscaled = metrics.get("penalties_unscaled", [])
    penalty_a = float(penalties_unscaled[-1]) if penalties_unscaled else 0.0
    penalty_a_sum = float(sum(penalties_unscaled[:-1])) if len(penalties_unscaled) > 1 else penalty_a

    chosen_nodes = metrics.get("chosen_nodes", [])
    penalty_b = replay_schedule_penalty(tasks, chosen_nodes, topology, path_calculator, config)

    diff = penalty_a - penalty_b
    rel = diff / penalty_b if penalty_b != 0 else float("inf")

    payload = {
        "penalty_from_rl_history": penalty_a,
        "penalty_from_rl_history_sum_steps": penalty_a_sum,
        "penalty_from_replay_schedule": penalty_b,
        "diff": diff,
        "relative_diff": rel,
    }

    out_path = os.path.join(result_path, "penalty_consistency_check.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("Penalty consistency check:")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Results saved to: {out_path}")
    print(f"End time={time.time()}")


if __name__ == "__main__":
    main()
