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


def dynamic_import_function(object_path):
    module, object, function_name = object_path.rsplit('.', 2)
    imported_module = importlib.import_module(module)
    obj_class = getattr(imported_module, object)
    return getattr(obj_class, function_name)


def dynamic_import(object_path: str, **module_kwargs):
    module, object = object_path.rsplit('.', 1)
    imported_module = importlib.import_module(module)
    obj_class = getattr(imported_module, object)
    return obj_class(**module_kwargs)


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
    args = parser.parse_args()

    Config.load_config(args.experiment_folder)
    config = Config.config()
    # Inject runtime argument into config
    config.mate.strict_test_period = args.strict_test
    if args.episodes >0:
        config.mate.episodes = args.episodes

    folder_name = datetime.now().strftime('%Y-%m-%d,%H-%M-%S')
    result_path = os.path.join(args.experiment_folder, args.name + '_' + folder_name)
    os.mkdir(result_path)
    shutil.copy(os.path.join(args.experiment_folder, 'config.yaml'), result_path)
    shutil.copy(os.path.join(args.experiment_folder, 'tasks.json'), result_path)
    shutil.copy(os.path.join(args.experiment_folder, 'topology.gml'), result_path)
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
