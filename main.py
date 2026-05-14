import importlib
import os
import shutil
import argparse
import time
from datetime import datetime
from cfn_stand.config import Config
from cfn_stand.history import HistoryTracker
from cfn_stand.logger import init_logger
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.controller import ExperimentController
from cfn_stand.resource_manager import ResourceManager
from cfn_stand.import_utils import dynamic_import, dynamic_import_function

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment_folder', type=str,
                        help='path to folder that contains experiment input data\n'
                             'data_examples in this repository is an example of the structure of this folder')
    parser.add_argument('-n', '--name', type=str, default='',
                        help='description of the experiment')
    parser.add_argument('-m', '--model', type=str, default=None,
                        help='path to folder of saved model to load into current experiment')
    parser.add_argument('--strict-test', type=int, default=0,
                        help='Run sequential evaluation on full dataset every N episodes. 0 to disable.')
    parser.add_argument('--episodes', type=int, default=0,
                        help='Number of episodes to run')
    parser.add_argument('--detailed', action='store_true',
                        help='Detailed mode: force strict_test_period=1 and plot train+validation each episode.')
    parser.add_argument('--device', type=str, default=None,
                        choices=['auto', 'cpu', 'cuda', 'mps'],
                        help='Training device preference: auto/cpu/cuda/mps')
    parser.add_argument('--num-envs', type=str, default=None,
                        help='Number of parallel envs. Use "none" to keep config/default.')
    parser.add_argument('--telemetry', action='store_true',
                        help='Enable runtime telemetry logging for performance analysis.')
    args = parser.parse_args()

    Config.load_config(args.experiment_folder)
    config = Config.config()
    # Inject runtime argument into config
    config.mate.strict_test_period = args.strict_test
    config.mate.detailed_mode = bool(args.detailed)
    if args.episodes >0:
        config.mate.episodes = args.episodes
    if args.device is not None:
        config.mate.device_preference = args.device
        if getattr(config, 'sl', None) is not None:
            config.sl.device_preference = args.device
    if args.num_envs is not None:
        if str(args.num_envs).lower() in ('none', 'null', 'default'):
            config.mate.num_envs = None
        else:
            config.mate.num_envs = int(args.num_envs)
    if args.telemetry:
        config.mate.telemetry_enabled = True

    folder_name = datetime.now().strftime('%Y-%m-%d,%H-%M-%S')
    result_path = os.path.join(args.experiment_folder, args.name + '_' + folder_name)
    os.mkdir(result_path)
    shutil.copy(os.path.join(args.experiment_folder, 'config.yaml'), result_path)
    shutil.copy(os.path.join(args.experiment_folder, 'tasks.json'), result_path)
    shutil.copy(os.path.join(args.experiment_folder, 'topology.gml'), result_path)
    extra_task_files = set(getattr(config.mate, 'train_task_files', []) or [])
    extra_task_files.update(getattr(config.mate, 'validation_task_files', []) or [])
    if getattr(config, 'sl', None) is not None:
        extra_task_files.update(getattr(config.sl, 'train_task_files', []) or [])
        extra_task_files.update(getattr(config.sl, 'validation_task_files', []) or [])
        extra_task_files.update(getattr(config.sl, 'diagnostic_task_files', []) or [])
    for task_file in sorted(extra_task_files):
        source_path = task_file if os.path.isabs(task_file) else os.path.join(args.experiment_folder, task_file)
        if not os.path.exists(source_path):
            continue
        destination_path = os.path.join(result_path, os.path.basename(task_file))
        if os.path.abspath(source_path) != os.path.abspath(destination_path):
            shutil.copy(source_path, destination_path)
    PhiCalculator.set_plot_folder(result_path)
    HistoryTracker.set_result_folder(result_path)

    init_logger(os.path.join(result_path, config.log_path), config.log_level, ['matplotlib'])

    phi_func = dynamic_import_function(config.phi)
    path_calculator = dynamic_import(config.path_calculator)

    resource_manager = ResourceManager(path_calculator,
                                       max_part_estimation_steps=config.mate.max_part_estimation_steps)
    algo = dynamic_import(
            config.algorithm,
            resource_manager=resource_manager, phi_func=phi_func, experiment_dir=result_path, model_dir=args.model
    )

    controller = ExperimentController(
            args.experiment_folder, config.mate.episode_duration, config.iterations,
            algo, path_calculator, phi_func, resource_manager, result_path,
            config.mate.phi_final_interval)
    controller.run()
    print(f"End time={time.time()}")
