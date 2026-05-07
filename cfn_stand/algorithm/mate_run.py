import os
import copy
import json
import networkx
from datetime import datetime
from typing import Optional, Callable

from cfn_stand.resource_manager import ResourceManager
from cfn_stand.algorithm.base import BaseAlgorithm
from cfn_stand.data_structures import Task
from cfn_stand.algorithm.mate.lib.run_experiment import Runner

from cfn_stand.config import Config
from cfn_stand.history import HistoryTracker
from cfn_stand.logger import init_logger
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.import_utils import dynamic_import, dynamic_import_function
import logging
LOG = logging.getLogger(__name__)

GREEDY_CLASS = "cfn_stand.algorithm.greedy_run.GreedyAlgorithm"


class MateAlgorithm(BaseAlgorithm):
    def __init__(self, resource_manager: ResourceManager, phi_func: Callable, experiment_dir: str, model_dir: str):
        super().__init__(resource_manager, phi_func, experiment_dir, model_dir)
        self._runner: Optional[Runner] = None
        self._greedy_baseline_done: bool = False
        self._greedy_baseline_phi: Optional[float] = None
        self._training_task_suites: list[dict] = []
        self._validation_task_suites: list[dict] = []

    def set_training_task_suites(self, suites: list[dict]) -> None:
        self._training_task_suites = suites
        if self._runner:
            self._runner.set_training_task_suites(suites)

    def set_validation_task_suites(self, suites: list[dict]) -> None:
        self._validation_task_suites = suites
        if self._runner:
            self._runner.set_validation_task_suites(suites)

    def _ensure_greedy_baseline_at_start(self, topology: networkx.MultiDiGraph, tasks: list[Task]) -> None:
        """
        Computes greedy_baseline into the results folder (self._experiment_dir/greedy_baseline) once.
        Metric formula matches plotter.py: after greedy.step(...) compute phi_func(...) on [0,last_time]. :contentReference[oaicite:9]{index=9}
        """
        if self._greedy_baseline_done:
            return

        # config must be loaded (defensive check)
        if Config.config() is None:
            Config.load_config(self._experiment_dir)
        cfg = Config.config()
        if cfg is None:
            raise RuntimeError("Config is not loaded, cannot compute greedy baseline.")

        baseline_dir = os.path.join(self._experiment_dir, "greedy_baseline")
        os.makedirs(baseline_dir, exist_ok=True)

        metrics_path = os.path.join(baseline_dir, "baseline_metrics.json")
        if os.path.exists(metrics_path):
            self._greedy_baseline_done = True
            try:
                with open(metrics_path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                self._greedy_baseline_phi = float(cached.get("phi"))
            except (OSError, ValueError, TypeError):
                LOG.warning("Failed to load cached greedy baseline phi from %s", metrics_path, exc_info=True)
            return

        # separate RM so baseline does not mutate training state
        prev_result_folder = getattr(HistoryTracker, "_result_folder", ".")
        prev_plot_folder = getattr(PhiCalculator, "_plot_folder", "./")

        try:
            path_calculator = dynamic_import(cfg.path_calculator)
            baseline_rm = ResourceManager(
                path_calculator,
                max_part_estimation_steps=cfg.mate.max_part_estimation_steps,
            )
    
            topo_copy = topology.copy()
            tasks_copy = copy.deepcopy(list(tasks))
    
            baseline_rm.initialize_topology(topo_copy)
    
            PhiCalculator.init_from_config()
            PhiCalculator.init_input_data_values([t.start_time for t in tasks_copy], len(topo_copy.nodes()))
    
            HistoryTracker.set_result_folder(baseline_dir)
            PhiCalculator.set_plot_folder(baseline_dir)
    
            log_path = os.path.join(baseline_dir, os.path.basename(cfg.log_path))
            init_logger(log_path, cfg.log_level, ["matplotlib"])
    
            phi_func = dynamic_import_function(cfg.phi)
    
            greedy_algo = dynamic_import(
                GREEDY_CLASS,
                resource_manager=baseline_rm,
                phi_func=phi_func,
                experiment_dir=baseline_dir,
                model_dir=None,
            )
            greedy_algo.step(topo_copy, tasks_copy, iteration_num=0)
    
            greedy_penalty = getattr(greedy_algo, "episode_penalty", 0.0)
            greedy_phi = getattr(greedy_algo, "final_phi", None)
            if greedy_phi is None and getattr(greedy_algo, "phi_history", None):
                greedy_phi = greedy_algo.phi_history[-1]
    
            # last_time exactly as in plotter.py :contentReference[oaicite:10]{index=10}
            if cfg.mate.phi_final_interval == "last_finish":
                last_time = baseline_rm.get_last_event_time()
            elif cfg.mate.phi_final_interval == "last_finish_or_spawn":
                last_time = max(baseline_rm.get_last_event_time(), baseline_rm.latest_task_spawn)
            else:
                last_time = baseline_rm.latest_task_deadline
    
            baseline_rm.perform_events(last_time + 1)
            penalty = baseline_rm.penalty_history.penalty_sum(0, last_time)
            phi_value = phi_func(baseline_rm.resource_history, baseline_rm.penalty_history, 0, last_time)
    
            metrics_payload = {
                "phi": float(phi_value),
                "greedy_phi": float(greedy_phi) if greedy_phi is not None else float(phi_value),
                "penalty": float(penalty),
                "greedy_penalty": float(greedy_penalty),
                "computed_at": datetime.now().isoformat(),
            }
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

            self._greedy_baseline_done = True
            self._greedy_baseline_phi = float(phi_value)
            LOG.info("Greedy baseline computed at start: %s", metrics_path)
        finally:
            HistoryTracker.set_result_folder(prev_result_folder)
            PhiCalculator.set_plot_folder(prev_plot_folder)
            os.makedirs(prev_result_folder, exist_ok=True)
            log_path = os.path.join(prev_result_folder, cfg.log_path)
            init_logger(log_path, cfg.log_level, ["matplotlib"])

    def step(self, topology: networkx.MultiDiGraph, tasks: list[Task], iteration_num: int) -> networkx.MultiDiGraph:
        # 1) baseline greedy - compute once up front so plotter.py can build intermediate plots
        self._ensure_greedy_baseline_at_start(topology, tasks)

        # 2) main RL experiment
        if not self._runner:
            self._runner = Runner(
                topology, self._resource_manager, self._phi,
                checkpoint_dir=os.path.join(self._experiment_dir, f'iteration{iteration_num}', 'model'),
                save_checkpoints=True, reload_model=bool(self._model_dir), model_dir=self._model_dir
            )
            if self._training_task_suites:
                self._runner.set_training_task_suites(self._training_task_suites)
            if self._validation_task_suites:
                self._runner.set_validation_task_suites(self._validation_task_suites)

        self._runner.update(tasks, os.path.join(self._experiment_dir, f'iteration{iteration_num}', 'model'))
        if self._greedy_phi:
            self._runner.set_greedy_phi(self._greedy_phi)
        elif self._greedy_baseline_phi is not None:
            # Pass the upfront greedy baseline so adaptive conservatism uses
            # an external reference (greedy phi) instead of self-referential
            # best_phi. This prevents the sawtooth caused by best_phi being
            # constantly redefined as a moving target.
            LOG.info(
                "Propagating greedy baseline phi=%.6f to RL agent as greedy_phi_reference.",
                self._greedy_baseline_phi,
            )
            self._runner.set_greedy_phi(self._greedy_baseline_phi)

        self._runner.run_experiment()
        return self._resource_manager.get_global_graph()
