import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from cfn_stand.data_structures.topology import Topology


PRESETS = {
    "light": {
        "time_horizon": 8000,
        "cpu_load": 0.55,
        "memory_load": 0.55,
        "duration_min": 250,
        "duration_max": 350,
        "size_min": 100,
        "size_max": 1200,
        "slack": 1.5,
        "memory_variance": 8.0,
    },
    "base": {
        "time_horizon": 10000,
        "cpu_load": 0.8,
        "memory_load": 0.8,
        "duration_min": 250,
        "duration_max": 350,
        "size_min": 100,
        "size_max": 1500,
        "slack": 1.3,
        "memory_variance": 10.0,
    },
    "heavy": {
        "time_horizon": 18000,
        "cpu_load": 0.9,
        "memory_load": 0.88,
        "duration_min": 250,
        "duration_max": 350,
        "size_min": 150,
        "size_max": 1800,
        "slack": 1.2,
        "memory_variance": 10.0,
    },
    "stress": {
        "time_horizon": 25000,
        "cpu_load": 0.95,
        "memory_load": 0.92,
        "duration_min": 220,
        "duration_max": 320,
        "size_min": 200,
        "size_max": 2200,
        "slack": 1.15,
        "memory_variance": 12.0,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate tasks.json for an experiment folder using the existing task_schedule generator."
    )
    parser.add_argument(
        "experiment_folder",
        help="Target experiment folder where tasks.json will be written.",
    )
    parser.add_argument(
        "--template-experiment",
        help="Optional source experiment folder to copy topology.gml, config.yaml and logging.yaml from.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="base",
        help="Generation preset used as the starting point.",
    )
    parser.add_argument(
        "--target-tasks",
        type=int,
        help="Approximate number of tasks to generate. If set, time horizon is derived automatically.",
    )
    parser.add_argument("--time-horizon", type=int, help="Schedule horizon T.")
    parser.add_argument("--cpu-load", type=float, help="Target CPU load L in [0, 1].")
    parser.add_argument("--memory-load", type=float, help="Target memory load M in [0, 1].")
    parser.add_argument("--duration-min", type=int, help="Minimum task duration C_min.")
    parser.add_argument("--duration-max", type=int, help="Maximum task duration C_max.")
    parser.add_argument("--size-min", type=int, help="Minimum transfer size V_min.")
    parser.add_argument("--size-max", type=int, help="Maximum transfer size V_max.")
    parser.add_argument("--slack", type=float, help="Directive interval expansion G.")
    parser.add_argument("--memory-variance", type=float, help="Memory variance multiplier M_var.")
    parser.add_argument("--parts", type=int, default=2, help="Maximum number of split parts.")
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.2,
        help="Fraction of tasks to combine when splittable mode is enabled.",
    )
    parser.add_argument(
        "--splittable",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable or disable splittable task generation.",
    )
    parser.add_argument(
        "--forced-destination",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate forced destination labels for each task.",
    )
    parser.add_argument(
        "--dirmode",
        choices=("random", "symmetric"),
        default="random",
        help="Directive interval generation mode passed to task_schedule/main.py.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible generation.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite tasks.json and generation metadata if they already exist.",
    )
    parser.add_argument(
        "--refresh-from-template",
        action="store_true",
        help="Copy config/topology/logging from the template even if those files already exist in the target folder.",
    )
    return parser.parse_args()


def ensure_file(source: Path, destination: Path, overwrite: bool) -> None:
    if not source.exists():
        return
    if destination.exists() and not overwrite:
        return
    shutil.copy2(source, destination)


def prepare_experiment_folder(target_dir: Path, template_dir: Path | None, refresh_from_template: bool) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    if template_dir is None:
        return

    ensure_file(
        template_dir / "topology.gml",
        target_dir / "topology.gml",
        overwrite=refresh_from_template or not (target_dir / "topology.gml").exists(),
    )
    ensure_file(
        template_dir / "config.yaml",
        target_dir / "config.yaml",
        overwrite=refresh_from_template or not (target_dir / "config.yaml").exists(),
    )
    ensure_file(
        template_dir / "logging.yaml",
        target_dir / "logging.yaml",
        overwrite=refresh_from_template or not (target_dir / "logging.yaml").exists(),
    )


def resolve_generator_config(args: argparse.Namespace, topology_path: Path) -> dict:
    cfg = dict(PRESETS[args.preset])
    overrides = {
        "time_horizon": args.time_horizon,
        "cpu_load": args.cpu_load,
        "memory_load": args.memory_load,
        "duration_min": args.duration_min,
        "duration_max": args.duration_max,
        "size_min": args.size_min,
        "size_max": args.size_max,
        "slack": args.slack,
        "memory_variance": args.memory_variance,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value

    if args.target_tasks is not None and args.time_horizon is not None:
        raise ValueError("Use either --target-tasks or --time-horizon, not both.")

    if cfg["duration_min"] > cfg["duration_max"]:
        raise ValueError("--duration-min must be <= --duration-max.")
    if cfg["size_min"] > cfg["size_max"]:
        raise ValueError("--size-min must be <= --size-max.")
    if not (0 < cfg["cpu_load"] <= 1):
        raise ValueError("--cpu-load must be in (0, 1].")
    if not (0 < cfg["memory_load"] <= 1):
        raise ValueError("--memory-load must be in (0, 1].")
    if cfg["slack"] <= 1:
        raise ValueError("--slack must be > 1.")

    if args.target_tasks is not None:
        topology = Topology(str(topology_path)).get()
        num_nodes = topology.number_of_nodes()
        avg_duration = (cfg["duration_min"] + cfg["duration_max"]) / 2
        cfg["time_horizon"] = math.ceil(args.target_tasks * avg_duration / (num_nodes * cfg["cpu_load"]))

    return {
        "T": int(cfg["time_horizon"]),
        "L": float(cfg["cpu_load"]),
        "M": float(cfg["memory_load"]),
        "C_min": int(cfg["duration_min"]),
        "C_max": int(cfg["duration_max"]),
        "V_min": int(cfg["size_min"]),
        "V_max": int(cfg["size_max"]),
        "G": float(cfg["slack"]),
        "Splittable": bool(args.splittable),
        "M_var": float(cfg["memory_variance"]),
        "Parts": int(args.parts),
        "Fraction": float(args.fraction),
        "Forced_destination": bool(args.forced_destination),
    }


def run_generator(
    repo_root: Path,
    generator_config: dict,
    topology_path: Path,
    dirmode: str,
    seed: int,
) -> tuple[Path, Path, str]:
    with tempfile.TemporaryDirectory(prefix="tasks_gen_", dir=repo_root) as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        shutil.copy2(topology_path, temp_dir / "topology.gml")
        with (temp_dir / "config.yaml").open("w", encoding="utf-8") as fh:
            yaml.safe_dump(generator_config, fh, sort_keys=False, allow_unicode=False)

        cmd = [
            sys.executable,
            "task_schedule/main.py",
            str(temp_dir),
            "--dirmode",
            dirmode,
            "--seed",
            str(seed),
        ]
        result = subprocess.run(
            cmd,
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )

        temp_name = temp_dir.name
        tasks_path = temp_dir / f"tasks_{temp_name}.json"
        schedule_path = temp_dir / f"schedule_{temp_name}.json"
        copied_tasks = repo_root / f".tmp_{temp_name}_tasks.json"
        copied_schedule = repo_root / f".tmp_{temp_name}_schedule.json"
        shutil.copy2(tasks_path, copied_tasks)
        shutil.copy2(schedule_path, copied_schedule)
        return copied_tasks, copied_schedule, result.stdout


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    target_dir = Path(args.experiment_folder).expanduser().resolve()
    template_dir = Path(args.template_experiment).expanduser().resolve() if args.template_experiment else None

    prepare_experiment_folder(target_dir, template_dir, args.refresh_from_template)

    topology_path = target_dir / "topology.gml"
    if not topology_path.exists():
        raise FileNotFoundError(
            f"topology.gml was not found in {target_dir}. "
            "Pass --template-experiment or create the experiment folder first."
        )

    tasks_output = target_dir / "tasks.json"
    schedule_output = target_dir / "tasks_generation_schedule.json"
    config_output = target_dir / "tasks_generation_config.yaml"
    if not args.overwrite:
        for path in (tasks_output, schedule_output, config_output):
            if path.exists():
                raise FileExistsError(
                    f"{path} already exists. Pass --overwrite if you want to replace generated task files."
                )

    generator_config = resolve_generator_config(args, topology_path)
    temp_tasks, temp_schedule, generator_stdout = run_generator(
        repo_root=repo_root,
        generator_config=generator_config,
        topology_path=topology_path,
        dirmode=args.dirmode,
        seed=args.seed,
    )

    try:
        shutil.move(temp_tasks, tasks_output)
        shutil.move(temp_schedule, schedule_output)
    finally:
        temp_tasks.unlink(missing_ok=True)
        temp_schedule.unlink(missing_ok=True)

    metadata = {
        "preset": args.preset,
        "seed": args.seed,
        "dirmode": args.dirmode,
        "target_tasks": args.target_tasks,
        "template_experiment": str(template_dir) if template_dir else None,
        "generator_config": generator_config,
        "generator_stdout": generator_stdout.strip().splitlines(),
    }
    with config_output.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(metadata, fh, sort_keys=False, allow_unicode=False)

    print(f"Generated tasks written to: {tasks_output}")
    print(f"Generation schedule written to: {schedule_output}")
    print(f"Generation config written to: {config_output}")
    print(generator_stdout.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
